"""Per-thread pub/sub of AG-UI events with a replay buffer.

This is what makes a conversation stream live in every tab: an agent run publishes its AG-UI events
here, and every open tab (SSE subscriber) of that thread receives each one.

Atomicity: everything that touches a channel's state (`seq`, `buffer`, `history`, `subscribers`,
`active_run_id`) runs synchronously, without an `await` in between, on the single event loop. So
"take a snapshot + replay the buffer + register for live events" can never miss or duplicate an
event that is published concurrently.

Single-process only: tabs connected to different workers or replicas don't share a channel.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from ag_ui.core import BaseEvent, MessagesSnapshotEvent
from pydantic_ai import CancellationToken
from pydantic_ai.messages import ModelMessage
from pydantic_ai.ui.ag_ui import AGUIAdapter

Item = tuple[int, BaseEvent]
"""An event and its sequence number (sent as the SSE `id:`, see `ThreadChannel.event_id`)."""


class ThreadNotFound(Exception):
    pass


@dataclass(eq=False)
class Subscriber:
    queue: asyncio.Queue[Item | None] = field(default_factory=asyncio.Queue[Item | None])
    """`None` is a sentinel telling the SSE endpoint to close the stream (eviction)."""


@dataclass(eq=False)
class ThreadChannel:
    thread_id: str
    history: list[ModelMessage]
    """Persisted (completed) messages, loaded from the ConversationStore. Cached here so snapshots can be
    taken synchronously (no `await` between snapshot, replay and subscribe)."""
    max_queue: int
    """A subscriber lagging further behind than this is evicted."""
    scope: str | None = None
    """Whose thread this is (the stored conversation's `scope`). It never changes for a thread."""
    epoch: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    """Identifies this channel's numbering. `seq` restarts at 0 with every new channel (e.g. after a
    server restart), so an id from another epoch must never be compared with `seq`."""
    seq: int = 0
    buffer: list[Item] = field(default_factory=list[Item])
    """Events of the current (or last) run. Cleared when a new run starts."""
    subscribers: set[Subscriber] = field(default_factory=set[Subscriber])
    active_run_id: str | None = None
    cancel_token: CancellationToken | None = None
    task: asyncio.Task[None] | None = None
    closed: bool = False
    """Set when the thread is deleted: a run that is still winding down must not save anything."""

    def event_id(self, seq: int) -> str:
        """The SSE `id:` of an event, which clients send back to resume."""
        return f"{self.epoch}-{seq}"

    def parse_event_id(self, event_id: str | None) -> int | None:
        """The sequence number to resume after, or `None` if the id isn't from this channel."""
        epoch, _, seq = (event_id or "").rpartition("-")
        return int(seq) if epoch == self.epoch and seq.isdecimal() else None

    def snapshot(self) -> MessagesSnapshotEvent:
        return MessagesSnapshotEvent(messages=AGUIAdapter.dump_messages(self.history))

    def publish(self, event: BaseEvent) -> int:
        self.seq += 1
        item = (self.seq, event)
        self.buffer.append(item)
        for sub in list(self.subscribers):
            if sub.queue.qsize() >= self.max_queue:
                # Never let a slow tab slow down the agent: drop it; its EventSource will reconnect
                # with Last-Event-ID and resync from the buffer or a fresh snapshot.
                self.subscribers.discard(sub)
                sub.queue.put_nowait(None)
            else:
                sub.queue.put_nowait(item)
        return self.seq

    def _can_resume(self, last_seq: int) -> bool:
        if last_seq > self.seq:
            return False
        if last_seq == self.seq:
            return True
        return bool(self.buffer) and self.buffer[0][0] <= last_seq + 1

    def subscribe(self, last_seq: int | None) -> Subscriber:
        sub = Subscriber()
        if last_seq is not None and self._can_resume(last_seq):
            # Reconnect: replay only the gap.
            for item in self.buffer:
                if item[0] > last_seq:
                    sub.queue.put_nowait(item)
        else:
            # Fresh tab (or gap too old): persisted history, then the in-progress run from RUN_STARTED.
            replay = self.buffer if self.active_run_id is not None else []
            # The snapshot doesn't include the events replayed after it, so it's numbered just before
            # them: a client that drops in between then resumes with the whole run.
            sub.queue.put_nowait((replay[0][0] - 1 if replay else self.seq, self.snapshot()))
            for item in replay:
                sub.queue.put_nowait(item)
        self.subscribers.add(sub)
        return sub

    def unsubscribe(self, sub: Subscriber) -> None:
        self.subscribers.discard(sub)

    def disconnect(self) -> None:
        """End every subscriber's stream."""
        for sub in self.subscribers:
            sub.queue.put_nowait(None)
        self.subscribers.clear()


Loaded = tuple[str | None, list[ModelMessage]]
"""A stored thread's scope and history."""


class InMemoryBroker:
    def __init__(self, load: Callable[[str], Awaitable[Loaded | None]], *, max_queue: int) -> None:
        self._load = load
        self._max_queue = max_queue
        self._channels: dict[str, ThreadChannel] = {}
        self._load_lock = asyncio.Lock()

    async def channel(self, thread_id: str) -> ThreadChannel:
        if (ch := self._channels.get(thread_id)) is not None:
            return ch
        async with self._load_lock:
            if (ch := self._channels.get(thread_id)) is not None:
                return ch
            loaded = await self._load(thread_id)
            if loaded is None:
                raise ThreadNotFound(thread_id)
            scope, history = loaded
            ch = self._channels[thread_id] = ThreadChannel(
                thread_id=thread_id, history=history, max_queue=self._max_queue, scope=scope
            )
            return ch

    def peek(self, thread_id: str) -> ThreadChannel | None:
        return self._channels.get(thread_id)

    def channels(self) -> list[ThreadChannel]:
        return list(self._channels.values())

    def drop(self, thread_id: str) -> None:
        """Forget a deleted thread: stop its run and end its subscribers' streams."""
        ch = self._channels.pop(thread_id, None)
        if ch is not None:
            ch.closed = True
            if ch.cancel_token is not None:
                ch.cancel_token.cancel()
            ch.disconnect()
