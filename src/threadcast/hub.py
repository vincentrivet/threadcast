"""Threads and their runs: each run is a background task, decoupled from any HTTP request, that
publishes its AG-UI events to every subscriber of the thread."""

from __future__ import annotations

import asyncio
import logging
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Generic, TypeVar, cast

from ag_ui.core import (
    EventType,
    RunAgentInput,
    RunErrorEvent,
    TextMessageContentEvent,
    TextMessageEndEvent,
    TextMessageStartEvent,
    UserMessage,
)
from pydantic_ai import Agent, CancellationToken
from pydantic_ai.agent import AgentRunResult
from pydantic_ai.conversation_store import ConversationConflict, ConversationRecord, ConversationStore
from pydantic_ai.exceptions import RunCancelled
from pydantic_ai.messages import ModelMessage
from pydantic_ai.ui.ag_ui import AGUIAdapter

from .broker import InMemoryBroker, ThreadChannel, ThreadNotFound

__all__ = ["RunInProgress", "Thread", "ThreadHub", "ThreadNotFound"]

log = logging.getLogger(__name__)

DepsT = TypeVar("DepsT")

DEFAULT_TITLE = "New chat"
RUN_FAILED_MESSAGE = "The assistant couldn't finish its answer. Please try again."


class RunInProgress(Exception):
    """The thread already has an active run (its id is `args[0]`)."""


@dataclass
class Thread:
    id: str
    title: str
    updated_at: datetime
    active_run_id: str | None = None


class ThreadHub(Generic[DepsT]):
    """Runs an agent on stored conversations and streams each run to everyone following the thread.

    Every operation takes a `scope`, which says whose threads it may touch: usually the authenticated
    user's id. A thread belongs to the scope it was created with, and to any other scope it doesn't
    exist. Without a scope, only threads created without one are reachable.

    Args:
        agent: The Pydantic AI agent that answers.
        store: Where conversations are kept. A thread is a stored conversation.
        max_queue: How many events a subscriber can lag behind before it's dropped (it reconnects).
        run_failed_message: What subscribers are told when a run fails. The actual error is only
            logged, since it can hold internal details.
    """

    def __init__(
        self,
        agent: Agent[DepsT, Any],
        store: ConversationStore,
        *,
        max_queue: int = 5000,
        run_failed_message: str = RUN_FAILED_MESSAGE,
    ) -> None:
        self.agent = agent
        self.store = store
        self.run_failed_message = run_failed_message
        self._broker = InMemoryBroker(self._load, max_queue=max_queue)
        self._deleting: set[str] = set()

    # --- threads ------------------------------------------------------------------------------------

    async def list_threads(self, *, scope: str | None = None) -> list[Thread]:
        # The store's own `scope=None` lists every scope, so the filter is needed for that case.
        records = await self.store.list_conversations(scope=scope)
        return [self._thread(r) for r in records if r.scope == scope]

    async def get_thread(self, thread_id: str, *, scope: str | None = None) -> Thread | None:
        record = await self._record(thread_id, scope)
        return self._thread(record) if record is not None else None

    async def create_thread(self, *, scope: str | None = None) -> Thread:
        """Create an empty conversation, so the thread exists (and lists) before its first message."""
        record = ConversationRecord(conversation_id=str(uuid.uuid4()), head_id=None, scope=scope)
        await self.store.write_record(record, expected_revision=None)
        return self._thread(record)

    async def delete_thread(self, thread_id: str, *, scope: str | None = None) -> bool:
        """Stop the thread's run, disconnect its subscribers and delete it. `False` if it doesn't exist."""
        if await self._record(thread_id, scope) is None:
            return False
        self._deleting.add(thread_id)
        try:
            self._broker.drop(thread_id)
            await self.store.delete(thread_id)
            # A channel that was being loaded while the store deleted the thread.
            self._broker.drop(thread_id)
        finally:
            self._deleting.discard(thread_id)
        return True

    async def channel(self, thread_id: str, *, scope: str | None = None) -> ThreadChannel:
        """The thread's live channel, to subscribe to. Raises `ThreadNotFound`."""
        ch = await self._broker.channel(thread_id)
        if ch.closed or ch.scope != scope or thread_id in self._deleting:
            raise ThreadNotFound(thread_id)
        return ch

    async def shutdown(self, *, grace: float = 10) -> None:
        """Stop every run and end every stream, when the server stops. `threads_router` calls it.

        Runs are stopped as `cancel_run` stops them, so their partial answers are saved. A run that
        hasn't stopped after `grace` seconds is cancelled outright, which keeps only the user's message.
        """
        channels = self._broker.channels()
        for ch in channels:
            if ch.cancel_token is not None:
                ch.cancel_token.cancel()
        tasks = [ch.task for ch in channels if ch.task is not None]
        if tasks:
            _, pending = await asyncio.wait(tasks, timeout=grace)
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.wait(pending)
        for ch in channels:
            ch.disconnect()

    # --- runs ---------------------------------------------------------------------------------------

    async def start_run(
        self,
        thread_id: str,
        text: str,
        message_id: str | None = None,
        *,
        deps: DepsT | None = None,
        scope: str | None = None,
    ) -> str:
        """Answer a user message in the background, and return the run id.

        Raises `ThreadNotFound`, or `RunInProgress` if the thread already has an active run.
        """
        if not text.strip():
            raise ValueError("Empty message")
        ch = await self.channel(thread_id, scope=scope)
        # No `await` between the check and the assignment: two tabs racing can't both start a run.
        if ch.active_run_id is not None:
            raise RunInProgress(ch.active_run_id)
        run_id = str(uuid.uuid4())
        ch.active_run_id = run_id
        ch.buffer.clear()
        ch.cancel_token = CancellationToken()
        message = UserMessage(id=message_id or str(uuid.uuid4()), content=text)
        ch.task = asyncio.create_task(self._execute(ch, run_id, text, message, deps))
        return run_id

    def cancel_run(self, thread_id: str, run_id: str, *, scope: str | None = None) -> bool:
        """Stop a run, keeping its partial answer. `False` if it isn't the thread's active run."""
        ch = self._broker.peek(thread_id)
        if ch is None or ch.scope != scope or ch.active_run_id != run_id or ch.cancel_token is None:
            return False
        ch.cancel_token.cancel()
        return True

    async def _execute(
        self, ch: ThreadChannel, run_id: str, text: str, message: UserMessage, deps: DepsT | None
    ) -> None:
        run_input = RunAgentInput(
            thread_id=ch.thread_id,
            run_id=run_id,
            messages=[message],
            state={},
            tools=[],
            context=[],
            forwarded_props={},
        )
        # With a `conversation_store`, the adapter loads the stored conversation, appends the new turn,
        # runs the agent, and saves what the run added (before `on_complete` is called). The server
        # therefore owns the history and every tab shares it.
        adapter = AGUIAdapter(
            agent=self.agent, run_input=run_input, conversation_store=self.store, conversation_scope=ch.scope
        )
        title = text.strip().splitlines()[0][:60]
        saved_history: list[ModelMessage] | None = None

        async def refresh_history() -> None:
            # Only becomes `ch.history` once the run is over: until then, tabs that join get the previous
            # history plus a replay of this run, which must not both contain it.
            nonlocal saved_history
            saved_history = await self._load_history(ch.thread_id)
            await self._title_if_untitled(ch, title)

        # Once the thread is deleted (`ch.closed`), nothing of its run is saved: the store would refuse
        # it, and that isn't a failure.

        async def on_complete(result: AgentRunResult[Any]) -> None:
            if not ch.closed:
                await refresh_history()  # already saved by the adapter

        async def on_cancel(cancelled: RunCancelled) -> None:
            if ch.closed:
                return
            # The adapter doesn't save stopped runs; keep the partial answer (marked `interrupted`).
            if cancelled.conversation is not None:
                await self.store.save(cancelled.conversation, scope=ch.scope)
            await refresh_history()

        async def keep_user_message() -> None:
            # The adapter only saves runs that complete; keep the user's message so it isn't lost.
            try:
                await self._save_user_message(ch, message)
                await refresh_history()
            except Exception:
                log.exception("Could not save the user message of run %s", run_id)

        async def on_failure(error: str) -> None:
            if ch.closed:
                log.debug("Agent run %s ended with its thread deleted: %s", run_id, error)
                return
            log.error("Agent run %s failed: %s", run_id, error)
            await keep_user_message()

        user_announced = False
        try:
            async for event in adapter.run_stream(
                conversation_id=ch.thread_id,
                deps=cast(DepsT, deps),  # `None` when the agent takes no deps
                cancellation_token=ch.cancel_token,
                on_complete=on_complete,
                on_cancel=on_cancel,
            ):
                if isinstance(event, RunErrorEvent):
                    await on_failure(event.message)
                    event = RunErrorEvent(message=self.run_failed_message)
                ch.publish(event)
                if not user_announced and event.type == EventType.RUN_STARTED:
                    # The adapter only streams the assistant side; broadcast the user's message so that
                    # tabs other than the sender see it immediately too.
                    ch.publish(TextMessageStartEvent(message_id=message.id, role="user"))
                    ch.publish(TextMessageContentEvent(message_id=message.id, delta=text))
                    ch.publish(TextMessageEndEvent(message_id=message.id))
                    user_announced = True
        except asyncio.CancelledError:
            # The task itself was cancelled: the server is stopping and the run didn't stop in time
            # (see `shutdown`), or stopped without `shutdown`. The answer is lost.
            if not ch.closed:
                log.warning("Agent run %s was interrupted", run_id)
                await keep_user_message()
            raise
        except Exception as e:  # the adapter normally turns errors into RUN_ERROR itself; a safety net
            log.exception("Agent run %s failed", run_id)
            await on_failure(str(e) or type(e).__name__)
            ch.publish(RunErrorEvent(message=self.run_failed_message))
        finally:
            if saved_history is not None:
                ch.history = saved_history
            ch.active_run_id = None
            ch.cancel_token = None
            ch.task = None
            # Re-sync every tab to the canonical persisted history (and its message ids).
            ch.publish(ch.snapshot())

    # --- store helpers ------------------------------------------------------------------------------

    def _thread(self, record: ConversationRecord) -> Thread:
        ch = self._broker.peek(record.conversation_id)
        return Thread(
            id=record.conversation_id,
            title=record.title or DEFAULT_TITLE,
            updated_at=record.updated_at,
            active_run_id=ch.active_run_id if ch is not None else None,
        )

    async def _record(self, thread_id: str, scope: str | None) -> ConversationRecord | None:
        """The thread's record if it belongs to `scope`. Stricter than the store, whose `None` is any scope."""
        record = await self.store.read_record(thread_id)
        return record if record is not None and record.scope == scope else None

    async def _load(self, thread_id: str) -> tuple[str | None, list[ModelMessage]] | None:
        """The thread's scope and history, for its channel."""
        record = await self.store.read_record(thread_id)
        history = await self._load_history(thread_id)
        return (record.scope, history) if record is not None and history is not None else None

    async def _load_history(self, thread_id: str) -> list[ModelMessage] | None:
        conversation = await self.store.load(thread_id)
        return list(conversation.messages) if conversation is not None else None

    async def _save_user_message(self, ch: ThreadChannel, message: UserMessage) -> None:
        """Append a user message on its own, unless the conversation already has it."""
        conversation = await self.store.load(ch.thread_id, scope=ch.scope)
        if conversation is None or any(m.id == message.id for m in AGUIAdapter.dump_messages(conversation.messages)):
            return
        conversation.messages.extend(AGUIAdapter.load_messages([message]))
        await self.store.save(conversation, scope=ch.scope)

    async def _title_if_untitled(self, ch: ThreadChannel, title: str) -> None:
        """Title the thread after its first message, never replacing a title already set."""
        try:
            await self.store.update(ch.thread_id, title=title, expected_title=None, scope=ch.scope)
        except ConversationConflict:
            pass
