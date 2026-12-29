"""Limits: how long a run may take, how many may run at once, and how long an unused thread stays in memory."""

import asyncio
from typing import Any

import pytest
from ag_ui.core import EventType
from pydantic_ai import Agent
from pydantic_ai.conversation_store import InMemoryConversationStore
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import FunctionModel

from support import WORDS, PausableStream, drain_run, stored, text_of, words
from threadcast import RunInProgress, ThreadHub, TooManyRuns
from threadcast.broker import InMemoryBroker
from threadcast.hub import RUN_TIMED_OUT_MESSAGE


def new_hub(model: PausableStream, **limits: Any) -> ThreadHub[None]:
    return ThreadHub(Agent(FunctionModel(stream_function=model.stream)), InMemoryConversationStore(), **limits)


async def test_a_run_that_takes_too_long_is_stopped_and_keeps_what_it_wrote(model):
    hub = new_hub(model, run_timeout=0.5)
    thread = await hub.create_thread()
    ch = await hub.channel(thread.id)
    tab = ch.subscribe(None)
    await tab.queue.get()
    model.pause_before = 10  # and it never goes on
    await hub.start_run(thread.id, "hello", "u-1")
    items = await drain_run(tab)

    # Subscribers are told why it stopped, and the thread is free again.
    assert [e.message for _, e in items if e.type == EventType.RUN_ERROR] == [RUN_TIMED_OUT_MESSAGE]
    assert not any(e.type == EventType.RUN_FINISHED for _, e in items)
    assert ch.active_run_id is None
    # The user's message and the partial answer are kept.
    final = items[-1][1].messages
    assert (final[0].id, final[0].content) == ("u-1", "hello")
    assert [m.content for m in final[1:]] == [words(10)]
    assert text_of(items) == words(10)

    hub.run_timeout = None
    model.resume()
    await hub.start_run(thread.id, "again")
    items = await drain_run(tab)
    assert any(e.type == EventType.RUN_FINISHED for _, e in items)
    assert len(await stored(hub, thread.id)) == 4


async def test_no_more_runs_than_max_runs(model):
    hub = new_hub(model, max_runs=1)
    first, second = await hub.create_thread(), await hub.create_thread()
    tab = (await hub.channel(first.id)).subscribe(None)
    model.pause_before = 5
    await hub.start_run(first.id, "one")

    with pytest.raises(TooManyRuns):
        await hub.start_run(second.id, "two")
    with pytest.raises(RunInProgress):  # still the answer for the busy thread itself
        await hub.start_run(first.id, "one more")

    model.resume()
    await drain_run(tab)
    tab = (await hub.channel(second.id)).subscribe(None)
    await hub.start_run(second.id, "two")
    assert text_of(await drain_run(tab)) == "".join(WORDS)


async def test_max_runs_per_scope_counts_each_scope_on_its_own(model):
    hub = new_hub(model, max_runs_per_scope=1)
    ada_1, ada_2 = await hub.create_thread(scope="ada"), await hub.create_thread(scope="ada")
    bob = await hub.create_thread(scope="bob")
    model.pause_before = 5
    await hub.start_run(ada_1.id, "one", scope="ada")

    with pytest.raises(TooManyRuns):
        await hub.start_run(ada_2.id, "two", scope="ada")
    await hub.start_run(bob.id, "three", scope="bob")

    tasks = [(await hub.channel(t.id, scope=s)).task for t, s in ((ada_1, "ada"), (bob, "bob"))]
    model.resume()
    await asyncio.gather(*tasks)
    await hub.start_run(ada_2.id, "two", scope="ada")


async def test_an_unused_thread_leaves_memory_and_comes_back_from_the_store(model):
    hub = new_hub(model, idle_seconds=0)
    thread = await hub.create_thread()
    ch = await hub.channel(thread.id)
    tab = ch.subscribe(None)
    await hub.start_run(thread.id, "remember me")
    last_id = ch.event_id((await drain_run(tab))[-1][0])

    assert await hub.channel(thread.id) is ch  # a subscriber keeps it in memory
    ch.unsubscribe(tab)
    again = await hub.channel(thread.id)
    assert again is not ch
    with pytest.raises(RuntimeError):
        ch.subscribe(None)

    # Nothing was lost: the history comes from the store, and a tab that resumes gets it whole.
    snap = again.subscribe(again.parse_event_id(last_id)).queue.get_nowait()[1]
    assert snap.type == EventType.MESSAGES_SNAPSHOT
    assert [m.content for m in snap.messages] == ["remember me", "".join(WORDS)]


async def test_a_thread_with_a_run_stays_in_memory(model):
    hub = new_hub(model, idle_seconds=0)
    thread = await hub.create_thread()
    model.pause_before = 5
    await hub.start_run(thread.id, "hello")  # with nobody following it
    ch = await hub.channel(thread.id)
    task = ch.task
    assert task is not None and await hub.channel(thread.id) is ch

    model.resume()
    await task
    assert await hub.channel(thread.id) is not ch
    assert len(await stored(hub, thread.id)) == 2


async def test_a_channel_is_dropped_once_it_has_been_idle_for_idle_seconds():
    now = 0.0

    async def load(thread_id: str) -> tuple[str | None, list[ModelMessage]]:
        return None, []

    broker = InMemoryBroker(load, max_queue=10, idle_seconds=60, clock=lambda: now)
    unused, followed = await broker.channel("unused"), await broker.channel("followed")
    tab = followed.subscribe(None)

    now = 59
    assert await broker.channel("unused") is unused  # asking for it isn't using it
    now = 70
    await broker.channel("other")
    assert broker.peek("unused") is None and unused.closed
    assert broker.peek("followed") is followed

    followed.unsubscribe(tab)  # idle from now on
    now = 120
    await broker.channel("other")
    assert broker.peek("followed") is followed
    now = 135
    await broker.channel("other")
    assert broker.peek("followed") is None
