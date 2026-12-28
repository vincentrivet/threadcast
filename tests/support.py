"""What the tests share: a model they can pause mid-answer, and ways to wait for a run without sleeping."""

import asyncio
from collections.abc import AsyncIterator, Callable

from ag_ui.core import EventType
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import AgentInfo

from threadcast import ThreadHub
from threadcast.broker import Item, Subscriber

WORDS = [f"w{i} " for i in range(30)]
TIMEOUT = 5


class PausableStream:
    """A model that streams words, and can stop before one of them until it's told to go on.

    Tests use it to act at a known point of an answer, rather than after a delay.
    """

    def __init__(self, words: list[str] | None = WORDS) -> None:
        self.words = words
        """What to answer, or `None` to answer the agent's instructions."""
        self.pause_before: int | None = None
        """The index of the word to stop before."""
        self.paused = asyncio.Event()
        self._resume = asyncio.Event()

    def resume(self, pause_before: int | None = None) -> None:
        """Go on, to the end or until just before another word."""
        self.pause_before = pause_before
        self.paused.clear()
        resume, self._resume = self._resume, asyncio.Event()
        resume.set()

    async def stream(self, messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str]:
        words = self.words if self.words is not None else [w + " " for w in (info.instructions or "").split()]
        for i, word in enumerate(words):
            if i == self.pause_before:
                self.paused.set()
                await self._resume.wait()
            yield word


async def eventually(condition: Callable[[], bool]) -> None:
    """Wait until `condition` holds."""
    async with asyncio.timeout(TIMEOUT):
        while not condition():  # noqa: ASYNC110 (the tests wait on plain state)
            await asyncio.sleep(0.001)


async def drain_run(sub: Subscriber) -> list[Item]:
    """Collect events until the post-run MESSAGES_SNAPSHOT that follows RUN_FINISHED/RUN_ERROR."""
    items: list[Item] = []
    ended = False
    async with asyncio.timeout(TIMEOUT):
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
    """The text streamed so far by `role`."""
    ids = {e.message_id for _, e in items if e.type == EventType.TEXT_MESSAGE_START and e.role == role}
    return "".join(e.delta for _, e in items if e.type == EventType.TEXT_MESSAGE_CONTENT and e.message_id in ids)


def words(n: int) -> str:
    """The first `n` words of the answer."""
    return "".join(WORDS[:n])


async def stored(hub: ThreadHub, thread_id: str) -> list[ModelMessage]:
    """The thread's messages as saved in the store."""
    conversation = await hub.store.load(thread_id)
    return list(conversation.messages) if conversation is not None else []
