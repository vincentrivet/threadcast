# threadcast

Live, shared AI threads for [Pydantic AI](https://ai.pydantic.dev) and FastAPI. Open the same
conversation in several tabs or devices: everyone sees the user's message, the answer as it streams,
tool calls, Stop and errors.

- **Runs outlive requests.** The agent runs in the background, so closing the tab doesn't stop it.
- **Join at any time.** A tab opened mid-answer gets the history, catches up, then follows live.
- **Reconnect without gaps.** Tabs resume from the last event they received.
- **One history, on the server.** It's saved through Pydantic AI's `ConversationStore`. Stopped answers
  are kept, and a failed run keeps the user's message.
- **Per-user threads.** Give the router the signed-in user, and each user only sees their own threads.
- **Standard events.** Streams carry [AG-UI](https://docs.ag-ui.com) events over SSE.

## Install

Not on PyPI yet:

```bash
uv add "threadcast @ git+https://github.com/vincentrivet/threadcast"
```

## Use

```python
from fastapi import FastAPI
from pydantic_ai import Agent
from pydantic_ai.conversation_store import InMemoryConversationStore
from threadcast import ThreadHub, threads_router

hub = ThreadHub(Agent("openai:gpt-5.2"), InMemoryConversationStore())  # or any ConversationStore
app = FastAPI()
app.include_router(threads_router(hub), prefix="/api/threads")
```

This example needs the `openai` extra: `uv add "pydantic-ai-slim[openai]"`.

| Endpoint | Role |
|---|---|
| `GET /api/threads` and `POST /api/threads` | List and create threads |
| `GET …/{id}` and `DELETE …/{id}` | Read (including `active_run_id`) and delete a thread |
| `POST …/{id}/runs` with `{"message": "..."}` | Start an answer. `202 {run_id}`, `409` if one is already running, or `429` past a [limit](#limits) |
| `POST …/{id}/runs/{run_id}/cancel` | Stop it, keeping the partial answer |
| `GET …/{id}/events` | The thread's event stream (SSE), for every tab including the sender's |

In the browser:

```js
const events = new EventSource(`/api/threads/${id}/events`);
events.onmessage = (e) => render(JSON.parse(e.data)); // AG-UI events
```

A stream starts with a `MESSAGES_SNAPSHOT` that replaces everything shown so far. If an answer is in
progress, its events follow from `RUN_STARTED`. `EventSource` resumes by itself after a network drop. To
resume with a new `EventSource`, pass `?last_event_id=`.

Browsers allow about 6 connections per host over HTTP/1.1, across all tabs. Close the stream while a tab
is hidden, or serve over HTTP/2.

### Agent dependencies

`get_deps` is a FastAPI dependency that returns the agent's `deps` for each run:

```python
def get_deps(request: Request) -> MyDeps: ...


app.include_router(threads_router(hub, get_deps=get_deps), prefix="/api/threads")
```

### Per-user threads

`get_scope` is a FastAPI dependency that returns whose threads a request may touch, usually the signed-in
user's id:

```python
def get_scope(user: User = Depends(current_user)) -> str:
    return user.id


app.include_router(threads_router(hub, get_scope=get_scope), prefix="/api/threads")
```

A thread belongs to the scope it was created with. For anyone else it doesn't exist: every endpoint
answers `404`. Raise `401` in the dependency for requests that aren't signed in. Without `get_scope`,
every caller shares the same threads.

### Limits

```python
hub = ThreadHub(
    agent,
    store,
    run_timeout=300,  # stop an answer after 5 minutes
    max_runs=50,  # answers in progress at once, for everyone
    max_runs_per_scope=3,  # and for each user
)
```

None of these is set by default.

- An answer that passes `run_timeout` is stopped. What it wrote so far is kept, and every tab gets a
  `RUN_ERROR` saying it took too long (`run_timed_out_message`).
- Past `max_runs` or `max_runs_per_scope`, starting an answer is refused with `429`.
- A thread with no tab open and no answer in progress leaves memory after `idle_seconds` (300 by default).
  It stays in the store, and is loaded again when someone opens it.

There is no rate limiting: use your app's middleware for that.

### Without the router

`ThreadHub` has the same operations as methods: `create_thread`, `list_threads`, `get_thread`,
`delete_thread`, `start_run` and `cancel_run`. Each takes the same `scope=`. To follow a thread, call
`(await hub.channel(thread_id)).subscribe(None)` and read events from the subscriber's `queue`. Subscribe
in that same expression: a channel nobody follows can be dropped from memory.

Call `await hub.shutdown()` when your app stops. The router does it for you.

## Limitations

- **One process.** Channels are in memory, so run a single worker.
- **Restarts.** When the server stops, answers in progress are stopped and saved as far as they got. If
  the process is killed instead, an answer in progress is lost, along with the message that asked for it.

## Develop

```bash
uv run pytest
uv run ruff check
uv run ruff format
uv run pyright
```

## License

[MIT](LICENSE)
