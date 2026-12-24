"""Threads and their runs: each run is a background task, decoupled from any HTTP request, that
publishes its AG-UI events to every subscriber of the thread."""

from __future__ import annotations

import asyncio
import logging
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Generic, TypeVar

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
        self._broker = InMemoryBroker(self._load_history, max_queue=max_queue)

    # --- threads ------------------------------------------------------------------------------------

    async def list_threads(self) -> list[Thread]:
        return [self._thread(r) for r in await self.store.list_conversations()]

    async def get_thread(self, thread_id: str) -> Thread | None:
        record = await self.store.read_record(thread_id)
        return self._thread(record) if record is not None else None

    async def create_thread(self) -> Thread:
        """Create an empty conversation, so the thread exists (and lists) before its first message."""
        record = ConversationRecord(conversation_id=str(uuid.uuid4()), head_id=None)
        await self.store.write_record(record, expected_revision=None)
        return self._thread(record)

    async def delete_thread(self, thread_id: str) -> bool:
        """Stop the thread's run, disconnect its subscribers and delete it. `False` if it doesn't exist."""
        self._broker.drop(thread_id)
        if await self.store.read_record(thread_id) is None:
            return False
        await self.store.delete(thread_id)
        return True

    async def channel(self, thread_id: str) -> ThreadChannel:
        """The thread's live channel, to subscribe to. Raises `ThreadNotFound`."""
        return await self._broker.channel(thread_id)

    # --- runs ---------------------------------------------------------------------------------------

    async def start_run(
        self, thread_id: str, text: str, message_id: str | None = None, *, deps: DepsT | None = None
    ) -> str:
        """Answer a user message in the background, and return the run id.

        Raises `ThreadNotFound`, or `RunInProgress` if the thread already has an active run.
        """
        if not text.strip():
            raise ValueError("Empty message")
        ch = await self._broker.channel(thread_id)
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

    def cancel_run(self, thread_id: str, run_id: str) -> bool:
        """Stop a run, keeping its partial answer. `False` if it isn't the thread's active run."""
        ch = self._broker.peek(thread_id)
        if ch is None or ch.active_run_id != run_id or ch.cancel_token is None:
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
        adapter = AGUIAdapter(agent=self.agent, run_input=run_input, conversation_store=self.store)
        title = text.strip().splitlines()[0][:60]
        saved_history: list[ModelMessage] | None = None

        async def refresh_history() -> None:
            # Only becomes `ch.history` once the run is over: until then, tabs that join get the previous
            # history plus a replay of this run, which must not both contain it.
            nonlocal saved_history
            saved_history = await self._load_history(ch.thread_id)
            await self._title_if_untitled(ch.thread_id, title)

        async def on_complete(result: AgentRunResult[Any]) -> None:
            await refresh_history()  # already saved by the adapter

        async def on_cancel(cancelled: RunCancelled) -> None:
            # The adapter doesn't save stopped runs; keep the partial answer (marked `interrupted`).
            if cancelled.conversation is not None:
                await self.store.save(cancelled.conversation)
            await refresh_history()

        async def on_failure(error: str) -> None:
            log.error("Agent run %s failed: %s", run_id, error)
            try:
                # The adapter doesn't save failed runs; keep the user's message so it isn't lost.
                await self._save_user_message(ch.thread_id, message)
                await refresh_history()
            except Exception:
                log.exception("Could not save the user message of failed run %s", run_id)

        user_announced = False
        try:
            async for event in adapter.run_stream(
                conversation_id=ch.thread_id,
                deps=deps,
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

    async def _load_history(self, thread_id: str) -> list[ModelMessage] | None:
        conversation = await self.store.load(thread_id)
        return list(conversation.messages) if conversation is not None else None

    async def _save_user_message(self, thread_id: str, message: UserMessage) -> None:
        """Append a user message on its own, unless the conversation already has it."""
        conversation = await self.store.load(thread_id)
        if conversation is None or any(m.id == message.id for m in AGUIAdapter.dump_messages(conversation.messages)):
            return
        conversation.messages.extend(AGUIAdapter.load_messages([message]))
        await self.store.save(conversation)

    async def _title_if_untitled(self, thread_id: str, title: str) -> None:
        """Title the thread after its first message, never replacing a title already set."""
        try:
            await self.store.update(thread_id, title=title, expected_title=None)
        except ConversationConflict:
            pass
