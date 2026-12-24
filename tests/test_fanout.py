"""Multi-subscriber fan-out tests: the core 'same conversation in several tabs' requirement."""

import asyncio
from collections.abc import AsyncIterator

import pytest
from ag_ui.core import EventType
from pydantic_ai import Agent
from pydantic_ai.conversation_store import InMemoryConversationStore
from pydantic_ai.models.function import AgentInfo, FunctionModel

from threadcast import RunInProgress, ThreadHub
from threadcast.broker import Item, Subscriber
from threadcast.hub import RUN_FAILED_MESSAGE

WORDS = [f"w{i} " for i in range(30)]


async def _fast_stream(messages, info: AgentInfo) -> AsyncIterator[str]:
    for w in WORDS:
        await asyncio.sleep(0.01)
        yield w


@pytest.fixture
def hub() -> ThreadHub[None]:
    return ThreadHub(Agent(FunctionModel(stream_function=_fast_stream)), InMemoryConversationStore())


async def drain_run(sub: Subscriber, timeout: float = 5) -> list[Item]:
    """Collect events until the post-run MESSAGES_SNAPSHOT that follows RUN_FINISHED/RUN_ERROR."""
    items: list[Item] = []
    ended = False
    async with asyncio.timeout(timeout):
        while True:
            item = await sub.queue.get()
            assert item is not None
            items.append(item)
            t = item[1].type
            if t in (EventType.RUN_FINISHED, EventType.RUN_ERROR):
                ended = True
            elif ended and t == EventType.MESSAGES_SNAPSHOT:
                return items


def text_of(items: list[Item], role: str = "assistant") -> str:
    ids = {e.message_id for _, e in items if e.type == EventType.TEXT_MESSAGE_START and e.role == role}
    return "".join(e.delta for _, e in items if e.type == EventType.TEXT_MESSAGE_CONTENT and e.message_id in ids)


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
    assert len(await hub._load_history(thread.id)) == 2
    # the stored user message keeps the id the tabs saw, so snapshots don't reorder/duplicate it
    user_ids = {e.message_id for _, e in a if e.type == EventType.TEXT_MESSAGE_START and e.role == "user"}
    assert final.messages[0].id in user_ids
    assert (await hub.get_thread(thread.id)).title == "hello"


async def test_late_joiner_catches_up_mid_run(hub):
    thread = await hub.create_thread()
    ch = await hub.channel(thread.id)
    await hub.start_run(thread.id, "first")
    early = ch.subscribe(None)
    await asyncio.sleep(0.15)  # run is mid-stream
    late = ch.subscribe(None)

    early_items, late_items = await asyncio.gather(drain_run(early), drain_run(late))
    assert late_items[0][1].type == EventType.MESSAGES_SNAPSHOT
    assert text_of(late_items) == text_of(early_items) == "".join(WORDS)


async def test_reconnect_with_last_event_id_replays_only_the_gap(hub):
    thread = await hub.create_thread()
    ch = await hub.channel(thread.id)
    tab = ch.subscribe(None)
    await tab.queue.get()  # snapshot
    await hub.start_run(thread.id, "hi")
    got: list[Item] = []
    for _ in range(6):
        got.append(await tab.queue.get())
    ch.unsubscribe(tab)  # "network drop"
    await asyncio.sleep(0.1)

    resumed = ch.subscribe(last_seq=got[-1][0])
    rest = await drain_run(resumed)
    seqs = [s for s, _ in got + rest]
    assert seqs == list(range(seqs[0], seqs[0] + len(seqs)))  # no gap, no duplicate
    assert text_of(got + rest) == "".join(WORDS)


async def test_second_run_rejected_while_busy_and_cancel_keeps_partial(hub):
    thread = await hub.create_thread()
    ch = await hub.channel(thread.id)
    tab = ch.subscribe(None)
    await tab.queue.get()
    run_id = await hub.start_run(thread.id, "one")
    with pytest.raises(RunInProgress):
        await hub.start_run(thread.id, "two")
    await asyncio.sleep(0.1)
    assert hub.cancel_run(thread.id, run_id)
    items = await drain_run(tab)
    assert ch.active_run_id is None
    partial = text_of(items)
    assert 0 < len(partial) < len("".join(WORDS))
    history = await hub._load_history(thread.id)
    assert len(history) == 2  # user prompt + partial (interrupted) answer saved via the store

    # The next turn continues from the stored conversation, partial answer included.
    await hub.start_run(thread.id, "three")
    await drain_run(tab)
    assert len(await hub._load_history(thread.id)) == 4


async def test_history_survives_restart(hub):
    """A fresh broker channel (as after a server restart) reloads the conversation from the store."""
    thread = await hub.create_thread()
    ch = await hub.channel(thread.id)
    tab = ch.subscribe(None)
    await tab.queue.get()
    await hub.start_run(thread.id, "remember me")
    await drain_run(tab)

    hub._broker._channels.clear()  # simulate restart
    ch2 = await hub.channel(thread.id)
    snap = (await ch2.subscribe(None).queue.get())[1]
    assert [m.role for m in snap.messages] == ["user", "assistant"]
    assert snap.messages[0].content == "remember me"


async def _failing_stream(messages, info: AgentInfo) -> AsyncIterator[str]:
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
    await asyncio.sleep(0.1)
    old_id = ch.event_id(ch.seq)
    assert ch.parse_event_id(old_id) == ch.seq
    await ch.task

    hub._broker._channels.clear()  # simulate restart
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


async def test_drop_right_after_snapshot_still_replays_the_run(hub):
    thread = await hub.create_thread()
    ch = await hub.channel(thread.id)
    await hub.start_run(thread.id, "hi")
    await asyncio.sleep(0.1)
    tab = ch.subscribe(None)
    seq, event = tab.queue.get_nowait()
    assert event.type == EventType.MESSAGES_SNAPSHOT
    ch.unsubscribe(tab)

    assert text_of(await drain_run(ch.subscribe(seq))) == "".join(WORDS)
