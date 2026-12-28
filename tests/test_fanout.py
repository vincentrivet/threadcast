"""Multi-subscriber fan-out tests: the core 'same conversation in several tabs' requirement."""

import asyncio
import logging
from collections.abc import AsyncIterator

import pytest
from ag_ui.core import EventType
from pydantic_ai import Agent
from pydantic_ai.conversation_store import InMemoryConversationStore
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import AgentInfo, FunctionModel

from support import WORDS, PausableStream, drain_run, eventually, stored, text_of, words
from threadcast import RunInProgress, ThreadHub, ThreadNotFound
from threadcast.broker import Item
from threadcast.hub import RUN_FAILED_MESSAGE


@pytest.fixture
def model() -> PausableStream:
    return PausableStream()


@pytest.fixture
def hub(model: PausableStream) -> ThreadHub[None]:
    return ThreadHub(Agent(FunctionModel(stream_function=model.stream)), InMemoryConversationStore())


def restarted(hub: ThreadHub[None]) -> ThreadHub[None]:
    """A new hub on the same store, as after a server restart."""
    return ThreadHub(hub.agent, hub.store)


async def test_two_tabs_receive_identical_stream(hub):
    thread = await hub.create_thread()
    ch = await hub.channel(thread.id)
    tab_a, tab_b = ch.subscribe(None), ch.subscribe(None)
    # both get the initial (empty) snapshot
    assert (await tab_a.queue.get())[1].type == EventType.MESSAGES_SNAPSHOT
    assert (await tab_b.queue.get())[1].type == EventType.MESSAGES_SNAPSHOT

    await hub.start_run(thread.id, "hello")
    a, b = await asyncio.gather(drain_run(tab_a), drain_run(tab_b))

    assert [s for s, _ in a] == [s for s, _ in b]
    assert text_of(a) == "".join(WORDS)
    assert text_of(a, "user") == "hello"  # the user's message is broadcast to observers too
    # persisted through the ConversationStore, and the final snapshot holds user + assistant
    final = a[-1][1]
    assert [m.role for m in final.messages] == ["user", "assistant"]
    assert len(await stored(hub, thread.id)) == 2
    # the stored user message keeps the id the tabs saw, so snapshots don't reorder/duplicate it
    user_ids = {e.message_id for _, e in a if e.type == EventType.TEXT_MESSAGE_START and e.role == "user"}
    assert final.messages[0].id in user_ids
    assert (await hub.get_thread(thread.id)).title == "hello"


async def test_late_joiner_catches_up_mid_run(hub, model):
    thread = await hub.create_thread()
    ch = await hub.channel(thread.id)
    model.pause_before = 10
    await hub.start_run(thread.id, "first")
    early = ch.subscribe(None)
    await eventually(lambda: text_of(ch.buffer) == words(10))
    late = ch.subscribe(None)
    model.resume()

    early_items, late_items = await asyncio.gather(drain_run(early), drain_run(late))
    assert late_items[0][1].type == EventType.MESSAGES_SNAPSHOT
    assert text_of(late_items) == text_of(early_items) == "".join(WORDS)


async def test_reconnect_with_last_event_id_replays_only_the_gap(hub, model):
    thread = await hub.create_thread()
    ch = await hub.channel(thread.id)
    tab = ch.subscribe(None)
    await tab.queue.get()  # snapshot
    model.pause_before = 5
    await hub.start_run(thread.id, "hi")
    got: list[Item] = []
    while text_of(got) != words(5):
        got.append(await asyncio.wait_for(tab.queue.get(), 5))
    ch.unsubscribe(tab)  # "network drop"
    model.resume(pause_before=15)  # the answer goes on while the tab is away
    await eventually(lambda: text_of(ch.buffer) == words(15))

    resumed = ch.subscribe(last_seq=got[-1][0])
    model.resume()
    rest = await drain_run(resumed)
    seqs = [s for s, _ in got + rest]
    assert seqs == list(range(seqs[0], seqs[0] + len(seqs)))  # no gap, no duplicate
    assert text_of(got + rest) == "".join(WORDS)


async def test_second_run_rejected_while_busy_and_cancel_keeps_partial(hub, model):
    thread = await hub.create_thread()
    ch = await hub.channel(thread.id)
    tab = ch.subscribe(None)
    await tab.queue.get()
    model.pause_before = 10
    run_id = await hub.start_run(thread.id, "one")
    with pytest.raises(RunInProgress):
        await hub.start_run(thread.id, "two")
    await eventually(lambda: text_of(ch.buffer) == words(10))
    assert hub.cancel_run(thread.id, run_id)
    items = await drain_run(tab)
    assert ch.active_run_id is None
    assert text_of(items) == words(10)
    assert len(await stored(hub, thread.id)) == 2  # user prompt + partial (interrupted) answer

    # The next turn continues from the stored conversation, partial answer included.
    model.resume()
    await hub.start_run(thread.id, "three")
    await drain_run(tab)
    assert len(await stored(hub, thread.id)) == 4


async def test_history_survives_restart(hub):
    thread = await hub.create_thread()
    ch = await hub.channel(thread.id)
    tab = ch.subscribe(None)
    await tab.queue.get()
    await hub.start_run(thread.id, "remember me")
    await drain_run(tab)

    ch2 = await restarted(hub).channel(thread.id)
    snap = (await ch2.subscribe(None).queue.get())[1]
    assert [m.role for m in snap.messages] == ["user", "assistant"]
    assert snap.messages[0].content == "remember me"


async def _failing_stream(messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
    yield "partial "
    raise RuntimeError("boom at secret-host.internal")


async def test_failed_run_keeps_user_message_and_hides_error_details(hub):
    thread = await hub.create_thread()
    ch = await hub.channel(thread.id)
    tab = ch.subscribe(None)
    await tab.queue.get()
    with hub.agent.override(model=FunctionModel(stream_function=_failing_stream)):
        await hub.start_run(thread.id, "my question", "u-1")
        items = await drain_run(tab)

    assert [e.message for _, e in items if e.type == EventType.RUN_ERROR] == [RUN_FAILED_MESSAGE]
    assert [(m.id, m.role, m.content) for m in items[-1][1].messages] == [("u-1", "user", "my question")]
    assert (await hub.get_thread(thread.id)).title == "my question"

    # The conversation can go on, and the unanswered message stays in it.
    await hub.start_run(thread.id, "again")
    final = (await drain_run(tab))[-1][1]
    assert [m.content for m in final.messages] == ["my question", "again", "".join(WORDS)]


async def test_event_id_from_before_a_restart_gets_a_fresh_snapshot(hub):
    thread = await hub.create_thread()
    ch = await hub.channel(thread.id)
    await hub.start_run(thread.id, "one")
    await ch.task
    old_id = ch.event_id(ch.seq)
    assert ch.parse_event_id(old_id) == ch.seq

    hub = restarted(hub)
    ch = await hub.channel(thread.id)
    tab = ch.subscribe(None)
    await hub.start_run(thread.id, "two")
    await drain_run(tab)  # the new numbering is now past the old id
    resumed = ch.subscribe(ch.parse_event_id(old_id))
    assert resumed.queue.get_nowait()[1].type == EventType.MESSAGES_SNAPSHOT


@pytest.mark.parametrize("event_id", [None, "", "12", "-", "other-3", "other-"])
async def test_foreign_event_ids_are_ignored(hub, event_id):
    ch = await hub.channel((await hub.create_thread()).id)
    assert ch.parse_event_id(event_id) is None


async def test_drop_right_after_snapshot_still_replays_the_run(hub, model):
    thread = await hub.create_thread()
    ch = await hub.channel(thread.id)
    model.pause_before = 10
    await hub.start_run(thread.id, "hi")
    await eventually(lambda: text_of(ch.buffer) == words(10))
    tab = ch.subscribe(None)
    seq, event = tab.queue.get_nowait()
    assert event.type == EventType.MESSAGES_SNAPSHOT
    ch.unsubscribe(tab)
    model.resume()

    assert text_of(await drain_run(ch.subscribe(seq))) == "".join(WORDS)


async def test_a_thread_only_exists_for_its_scope(hub, model):
    thread = await hub.create_thread(scope="ada")
    ch = await hub.channel(thread.id, scope="ada")
    model.pause_before = 10
    run_id = await hub.start_run(thread.id, "hello", scope="ada")
    await eventually(lambda: text_of(ch.buffer) == words(10))

    # Another user, and a caller that names no scope, can't see it, follow it or change it.
    for other in ("bob", None):
        assert await hub.list_threads(scope=other) == []
        assert await hub.get_thread(thread.id, scope=other) is None
        with pytest.raises(ThreadNotFound):
            await hub.channel(thread.id, scope=other)
        with pytest.raises(ThreadNotFound):
            await hub.start_run(thread.id, "let me in", scope=other)
        assert not hub.cancel_run(thread.id, run_id, scope=other)
        assert not await hub.delete_thread(thread.id, scope=other)
    assert ch.active_run_id == run_id and not ch.closed

    tab = ch.subscribe(None)
    model.resume()
    await drain_run(tab)
    assert [t.id for t in await hub.list_threads(scope="ada")] == [thread.id]
    assert len(await stored(hub, thread.id)) == 2
    assert (await hub.store.read_record(thread.id)).scope == "ada"

    # Threads created without a scope are a space of their own.
    shared = await hub.create_thread()
    assert [t.id for t in await hub.list_threads()] == [shared.id]
    assert await hub.get_thread(shared.id, scope="ada") is None


async def test_deleting_a_thread_mid_run_is_not_a_failure(hub, model, caplog):
    caplog.set_level(logging.DEBUG, logger="threadcast")
    thread = await hub.create_thread()
    ch = await hub.channel(thread.id)
    tab = ch.subscribe(None)
    model.pause_before = 10
    await hub.start_run(thread.id, "hello")
    await eventually(lambda: text_of(ch.buffer) == words(10))
    task = ch.task

    assert await hub.delete_thread(thread.id)
    await task
    assert await hub.get_thread(thread.id) is None
    assert await hub.list_threads() == []
    assert [r.message for r in caplog.records if r.levelno >= logging.WARNING] == []
    # The tab's stream was ended.
    received = [tab.queue.get_nowait() for _ in range(tab.queue.qsize())]
    assert received[-1] is None
    with pytest.raises(ThreadNotFound):
        await hub.channel(thread.id)


async def test_shutdown_keeps_the_partial_answer(hub, model):
    thread = await hub.create_thread()
    ch = await hub.channel(thread.id)
    tab = ch.subscribe(None)
    model.pause_before = 10
    await hub.start_run(thread.id, "do not lose me")
    await eventually(lambda: text_of(ch.buffer) == words(10))

    await hub.shutdown()
    assert ch.task is None and ch.subscribers == set()
    received = [tab.queue.get_nowait() for _ in range(tab.queue.qsize())]
    assert received[-1] is None  # the tab's stream was ended

    snap = (await (await restarted(hub).channel(thread.id)).subscribe(None).queue.get())[1]
    assert [m.content for m in snap.messages] == ["do not lose me", words(10)]


async def test_a_killed_run_keeps_the_user_message(hub, model):
    thread = await hub.create_thread()
    ch = await hub.channel(thread.id)
    model.pause_before = 10
    await hub.start_run(thread.id, "do not lose me", "u-1")
    await eventually(lambda: text_of(ch.buffer) == words(10))
    task = ch.task

    task.cancel()  # what a server that stops without `shutdown` does to its tasks
    with pytest.raises(asyncio.CancelledError):
        await task

    snap = (await (await restarted(hub).channel(thread.id)).subscribe(None).queue.get())[1]
    assert [(m.id, m.content) for m in snap.messages] == [("u-1", "do not lose me")]
