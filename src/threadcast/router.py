"""REST + SSE endpoints for a `ThreadHub`."""

from collections.abc import AsyncGenerator, AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any

from fastapi import APIRouter, Depends, Header, HTTPException, Query, status
from pydantic import BaseModel, ConfigDict, Field
from sse_starlette import EventSourceResponse, ServerSentEvent

from .hub import RunInProgress, ThreadHub, ThreadNotFound, TooManyRuns


class ThreadOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    title: str
    updated_at: datetime
    active_run_id: str | None = None


class RunIn(BaseModel):
    message: str = Field(min_length=1, max_length=50_000)
    message_id: str | None = None


class RunOut(BaseModel):
    run_id: str


def _none() -> None:
    return None


def threads_router(
    hub: ThreadHub[Any],
    *,
    get_deps: Callable[..., Any] | None = None,
    get_scope: Callable[..., str | None] | None = None,
    ping_seconds: int = 15,
) -> APIRouter:
    """The hub's endpoints, to include in an app with a prefix such as `/api/threads`.

    When the app stops, the router stops the hub's runs (see `ThreadHub.shutdown`).

    Args:
        hub: The hub to serve.
        get_deps: A FastAPI dependency that returns the agent's `deps` for a run.
        get_scope: A FastAPI dependency that returns whose threads the request may touch, usually the
            authenticated user's id. Every endpoint then only sees that scope's threads, and answers 404
            for the others. Without it, every caller shares the same threads.
        ping_seconds: How often to ping idle streams.
    """

    @asynccontextmanager
    async def lifespan(_: Any) -> AsyncGenerator[None, None]:
        yield
        await hub.shutdown()

    router = APIRouter(tags=["threads"], lifespan=lifespan)
    scope_dep = Depends(get_scope or _none)

    @router.get("")
    async def list_threads(scope: str | None = scope_dep) -> list[ThreadOut]:
        return [ThreadOut.model_validate(t) for t in await hub.list_threads(scope=scope)]

    @router.post("", status_code=status.HTTP_201_CREATED)
    async def create_thread(scope: str | None = scope_dep) -> ThreadOut:
        return ThreadOut.model_validate(await hub.create_thread(scope=scope))

    @router.get("/{thread_id}")
    async def get_thread(thread_id: str, scope: str | None = scope_dep) -> ThreadOut:
        thread = await hub.get_thread(thread_id, scope=scope)
        if thread is None:
            raise HTTPException(404, "Thread not found")
        return ThreadOut.model_validate(thread)

    @router.delete("/{thread_id}", status_code=status.HTTP_204_NO_CONTENT)
    async def delete_thread(thread_id: str, scope: str | None = scope_dep) -> None:
        if not await hub.delete_thread(thread_id, scope=scope):
            raise HTTPException(404, "Thread not found")

    @router.post("/{thread_id}/runs", status_code=status.HTTP_202_ACCEPTED)
    async def create_run(
        thread_id: str, body: RunIn, deps: Any = Depends(get_deps or _none), scope: str | None = scope_dep
    ) -> RunOut:
        """Start an agent run in the background. The response is NOT the stream: every tab (including
        this one) receives the run's events through `GET /events`."""
        if not body.message.strip():
            raise HTTPException(422, "Empty message")
        try:
            run_id = await hub.start_run(thread_id, body.message, body.message_id, deps=deps, scope=scope)
        except ThreadNotFound:
            raise HTTPException(404, "Thread not found") from None
        except RunInProgress as e:
            raise HTTPException(409, f"A run is already in progress ({e.args[0]})") from None
        except TooManyRuns:
            raise HTTPException(429, "Too many answers are in progress. Try again in a moment.") from None
        return RunOut(run_id=run_id)

    @router.post("/{thread_id}/runs/{run_id}/cancel", status_code=status.HTTP_202_ACCEPTED)
    async def cancel_run(thread_id: str, run_id: str, scope: str | None = scope_dep) -> None:
        if not hub.cancel_run(thread_id, run_id, scope=scope):
            raise HTTPException(404, "No such active run")

    @router.get("/{thread_id}/events")
    async def events(
        thread_id: str,
        last_event_id: str | None = Header(default=None),
        resume_from: str | None = Query(default=None, alias="last_event_id"),
        scope: str | None = scope_dep,
    ) -> EventSourceResponse:
        """Long-lived SSE stream of AG-UI events for a thread. Open one per tab.

        - Fresh connection: MESSAGES_SNAPSHOT of the persisted history, then the in-progress run (if any)
          replayed from RUN_STARTED, then live events.
        - Reconnection (the browser sends `Last-Event-ID`; a tab opening a new `EventSource`, which can't
          set headers, sends `?last_event_id=`): only the missed events, or a fresh snapshot if
          the gap is no longer buffered.
        - Pings are `ping` events rather than SSE comments, so clients can detect a dead connection.
        """
        try:
            await hub.channel(thread_id, scope=scope)
        except ThreadNotFound:
            raise HTTPException(404, "Thread not found") from None

        async def stream() -> AsyncIterator[dict[str, str]]:
            # Subscribe once the response is being sent, not before: a subscriber registered for a
            # stream that never starts would never be removed, and would keep its channel in memory.
            try:
                ch = await hub.channel(thread_id, scope=scope)
            except ThreadNotFound:  # deleted in between
                return
            # The header is newer than the URL when the browser reconnects by itself.
            sub = ch.subscribe(ch.parse_event_id(last_event_id or resume_from))
            try:
                while True:
                    item = await sub.queue.get()
                    if item is None:  # evicted or thread deleted
                        break
                    seq, event = item
                    yield {"id": ch.event_id(seq), "data": event.model_dump_json(by_alias=True, exclude_none=True)}
            finally:
                ch.unsubscribe(sub)

        return EventSourceResponse(
            stream(),
            ping=ping_seconds,
            ping_message_factory=lambda: ServerSentEvent(event="ping", data="ping"),
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return router
