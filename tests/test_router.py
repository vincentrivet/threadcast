"""The endpoints over real HTTP, since SSE streams never end on their own."""

import asyncio
import json
from collections.abc import AsyncIterator

import httpx
import pytest
import uvicorn
from fastapi import FastAPI, Header
from pydantic_ai import Agent, RunContext
from pydantic_ai.conversation_store import InMemoryConversationStore
from pydantic_ai.models.function import AgentInfo, FunctionModel

from threadcast import ThreadHub, threads_router

API = "/api/threads"


async def _echo_instructions(messages, info: AgentInfo) -> AsyncIterator[str]:
    for word in (info.instructions or "").split():
        await asyncio.sleep(0.05)
        yield word + " "


@pytest.fixture
async def client():
    agent = Agent(FunctionModel(stream_function=_echo_instructions), deps_type=str)

    @agent.instructions
    def greet(ctx: RunContext[str]) -> str:
        return f"hello {ctx.deps} and welcome"

    def current_user(x_user: str = Header(default="nobody")) -> str:
        return x_user

    app = FastAPI()
    app.include_router(
        threads_router(ThreadHub(agent, InMemoryConversationStore()), get_deps=current_user), prefix=API
    )
    server = uvicorn.Server(uvicorn.Config(app, port=0, log_level="warning"))
    task = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.01)
    port = server.servers[0].sockets[0].getsockname()[1]
    async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", timeout=5) as c:
        yield c
    server.should_exit = True
    await task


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


async def test_run_streams_to_every_tab_with_deps(client):
    thread = (await client.post(API)).json()
    url = f"{API}/{thread['id']}"
    tabs = [asyncio.create_task(follow(client, f"{url}/events")) for _ in range(2)]
    await asyncio.sleep(0.2)

    r = await client.post(f"{url}/runs", json={"message": "hi"}, headers={"X-User": "ada"})
    assert r.status_code == 202
    assert (await client.get(url)).json()["active_run_id"] == r.json()["run_id"]
    assert (await client.post(f"{url}/runs", json={"message": "again"})).status_code == 409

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


async def test_errors(client):
    for method, path in [("GET", "/nope"), ("DELETE", "/nope"), ("GET", "/nope/events"), ("POST", "/nope/runs/x/cancel")]:
        assert (await client.request(method, API + path)).status_code == 404
    assert (await client.post(f"{API}/nope/runs", json={"message": "hi"})).status_code == 404
    thread = (await client.post(API)).json()
    assert (await client.post(f"{API}/{thread['id']}/runs", json={"message": "  "})).status_code == 422
    assert (await client.delete(f"{API}/{thread['id']}")).status_code == 204
    assert (await client.get(API)).json() == []
