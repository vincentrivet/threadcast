"""The endpoints over real HTTP, since SSE streams never end on their own."""

import asyncio
import json
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass

import httpx
import pytest
import uvicorn
from fastapi import FastAPI, Header
from pydantic_ai import Agent, RunContext
from pydantic_ai.conversation_store import InMemoryConversationStore
from pydantic_ai.models.function import FunctionModel

from support import PausableStream, eventually, stored
from threadcast import ThreadHub, threads_router

API = "/api/threads"
ADA, BOB = {"X-User": "ada"}, {"X-User": "bob"}


@dataclass
class Served:
    client: httpx.AsyncClient
    """Signed in as ada, unless a request says otherwise."""
    hub: ThreadHub[str]
    model: PausableStream
    stop: Callable[[], Awaitable[None]]
    """Stop the server, as a deploy does."""


@pytest.fixture
async def served() -> AsyncIterator[Served]:
    model = PausableStream(words=None)
    agent = Agent(FunctionModel(stream_function=model.stream), deps_type=str)

    @agent.instructions
    def greet(ctx: RunContext[str]) -> str:
        return f"hello {ctx.deps} and welcome"

    def current_user(x_user: str = Header()) -> str:
        return x_user

    hub = ThreadHub(agent, InMemoryConversationStore())
    app = FastAPI()
    app.include_router(threads_router(hub, get_deps=current_user, get_scope=current_user), prefix=API)
    server = uvicorn.Server(uvicorn.Config(app, port=0, log_level="warning"))
    task = asyncio.create_task(server.serve())
    while not server.started:  # noqa: ASYNC110 (uvicorn has no event for it)
        await asyncio.sleep(0.01)
    port = server.servers[0].sockets[0].getsockname()[1]

    async def stop() -> None:
        server.should_exit = True
        await task

    async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", timeout=5, headers=ADA) as client:
        yield Served(client, hub, model, stop)
    await stop()


async def follow(client: httpx.AsyncClient, url: str) -> list[tuple[str, dict]]:
    """`(id, event)` pairs until the snapshot that ends a run."""
    events: list[tuple[str, dict]] = []
    event_id, ended = "", False
    async with client.stream("GET", url) as r:
        async for line in r.aiter_lines():
            if line.startswith("id:"):
                event_id = line[3:].strip()
            elif line.startswith("data:"):
                event = json.loads(line[5:])
                events.append((event_id, event))
                ended = ended or event["type"] == "RUN_FINISHED"
                if ended and event["type"] == "MESSAGES_SNAPSHOT":
                    break
    return events


async def test_run_streams_to_every_tab_with_deps(served):
    client, model = served.client, served.model
    thread = (await client.post(API)).json()
    url = f"{API}/{thread['id']}"
    tabs = [asyncio.create_task(follow(client, f"{url}/events")) for _ in range(2)]
    ch = await served.hub.channel(thread["id"], scope="ada")
    await eventually(lambda: len(ch.subscribers) == 2)

    model.pause_before = 2
    r = await client.post(f"{url}/runs", json={"message": "hi"})
    assert r.status_code == 202
    await model.paused.wait()
    assert (await client.get(url)).json()["active_run_id"] == r.json()["run_id"]
    assert (await client.post(f"{url}/runs", json={"message": "again"})).status_code == 409
    model.resume()

    a, b = await asyncio.gather(*tabs)
    assert a == b
    assert [m["content"] for m in a[-1][1]["messages"]] == ["hi", "hello ada and welcome "]
    assert [t["title"] for t in (await client.get(API)).json()] == ["hi"]

    # Both ways to resume get only the missed events.
    async with client.stream("GET", f"{url}/events", headers={"Last-Event-ID": a[3][0]}) as r:
        first = [line async for line in _take(r.aiter_lines(), 1)]
    assert first == [f"id: {a[4][0]}"]
    assert await follow(client, f"{url}/events?last_event_id={a[3][0]}") == a[4:]


async def _take(lines: AsyncIterator[str], n: int) -> AsyncIterator[str]:
    async for line in lines:
        yield line
        n -= 1
        if n == 0:
            return


async def test_errors(served):
    client = served.client
    for method, path in [
        ("GET", "/nope"),
        ("DELETE", "/nope"),
        ("GET", "/nope/events"),
        ("POST", "/nope/runs/x/cancel"),
    ]:
        assert (await client.request(method, API + path)).status_code == 404
    assert (await client.post(f"{API}/nope/runs", json={"message": "hi"})).status_code == 404
    thread = (await client.post(API)).json()
    assert (await client.post(f"{API}/{thread['id']}/runs", json={"message": "  "})).status_code == 422
    assert (await client.delete(f"{API}/{thread['id']}")).status_code == 204
    assert (await client.get(API)).json() == []


async def test_another_users_thread_is_not_found(served):
    client, model = served.client, served.model
    thread = (await client.post(API)).json()
    url = f"{API}/{thread['id']}"
    model.pause_before = 2
    run_id = (await client.post(f"{url}/runs", json={"message": "hi"})).json()["run_id"]
    await model.paused.wait()

    assert (await client.get(API, headers=BOB)).json() == []
    for method, path, body in [
        ("GET", url, None),
        ("GET", f"{url}/events", None),
        ("POST", f"{url}/runs", {"message": "let me in"}),
        ("POST", f"{url}/runs/{run_id}/cancel", None),
        ("DELETE", url, None),
    ]:
        assert (await client.request(method, path, json=body, headers=BOB)).status_code == 404, (method, path)

    # Ada's run was left alone.
    assert (await client.get(url)).json()["active_run_id"] == run_id
    model.resume()
    await eventually(lambda: served.hub._broker.peek(thread["id"]).active_run_id is None)
    assert len(await stored(served.hub, thread["id"])) == 2


async def test_too_many_runs_is_refused(served):
    client, model = served.client, served.model
    served.hub.max_runs = 1
    first, second = (await client.post(API)).json(), (await client.post(API)).json()
    model.pause_before = 2
    assert (await client.post(f"{API}/{first['id']}/runs", json={"message": "hi"})).status_code == 202
    await model.paused.wait()

    assert (await client.post(f"{API}/{second['id']}/runs", json={"message": "hi"})).status_code == 429
    model.resume()
    await eventually(lambda: served.hub._broker.peek(first["id"]).active_run_id is None)
    assert (await client.post(f"{API}/{second['id']}/runs", json={"message": "hi"})).status_code == 202


async def test_stopping_the_server_keeps_the_partial_answer(served):
    client, model = served.client, served.model
    thread = (await client.post(API)).json()
    model.pause_before = 2
    await client.post(f"{API}/{thread['id']}/runs", json={"message": "hi"})
    await model.paused.wait()
    ch = await served.hub.channel(thread["id"], scope="ada")
    await eventually(lambda: any(e.type == "TEXT_MESSAGE_CONTENT" and e.delta == "ada " for _, e in ch.buffer))

    await served.stop()
    history = await stored(served.hub, thread["id"])
    assert [type(m).__name__ for m in history] == ["ModelRequest", "ModelResponse"]
    assert history[1].parts[0].content == "hello ada "
