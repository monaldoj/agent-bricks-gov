"""Browser UI and managed-state demo controls for an Agent Bricks agent project."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import time
import uuid
from collections import OrderedDict
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from agent.documents import (
    MAX_UPLOAD_BYTES,
    DocumentError,
    document_scope,
    parse_document,
    session_documents,
)
from databricks_agentkit import workspace_client
from databricks_agentkit.runtime.auth import AuthError, RequestAuthContext
from databricks_agentkit.runtime.model_services import list_ai_gateway_model_services
from databricks_agentkit.runtime.store import runtime_store_is_persistent_environment

_UI_ROOT = Path(__file__).resolve().parent.parent / "ui"
# Genie IDs are hex-like; anything else is rejected before it is spliced into a Genie resource name.
_GENIE_ID = r"^[A-Za-z0-9_-]{1,128}$"
_SEARCH_SESSION_LIMIT = 50
# Digest reads are independent store calls; a wide fan-out turns ~9 sequential waves into ~2.
_DIGEST_CONCURRENCY = 25
_DIGEST_CACHE_LIMIT = 256
# (session_id, last_activity_time) -> {"title", "text"}; a session's digest changes only when it is active.
_DIGEST_CACHE: OrderedDict[tuple[str, str], dict[str, str]] = OrderedDict()
_INSTANCE_ID = uuid.uuid4().hex[:12]  # identifies this process in the UI
_AGENTS_API = "/api/2.0/agents"
_MESSAGE_ROLES = {
    "ai",
    "assistant",
    "developer",
    "function",
    "human",
    "human_decision",
    "system",
    "tool",
    "user",
}


class MemoryEntryRequest(BaseModel):
    path: str = Field(min_length=1, pattern=r"^/")
    content: str = Field(min_length=1)
    description: str | None = None


class MemorySearchRequest(BaseModel):
    # No actor field: memory is always read for the signed-in viewer, never for a supplied identity.
    query: str = Field(min_length=1)
    limit: int = Field(default=10, ge=1, le=100)


class SessionItemsRequest(BaseModel):
    items: list[dict[str, Any]] = Field(min_length=1)


_USER_HEADERS = ("x-forwarded-email", "x-forwarded-user")


def _memory_store() -> str:
    # Same resolution the agent uses (AGENT_MEMORY_STORE env → agent.toml binding), so the demo
    # panels reflect exactly the store the agent reads/writes.
    from databricks_agentkit.runtime.tool_manifest import resolve_memory_store

    return (resolve_memory_store() or "").strip().strip("/")


def _session_store() -> str:
    from databricks_agentkit.runtime.tool_manifest import resolve_session_store

    return (resolve_session_store() or "").strip()


def _request_actor(request: Request) -> str:
    """The actor for a demo request — the signed-in user, so the panels show that user's own data.

    Mirrors how the agent resolves its actor (same forwarded-identity headers), so the memory and
    session views here list exactly what the agent reads/writes for the current user. Falls back to
    ``"agent"`` locally / when unauthenticated.
    """
    for header in _USER_HEADERS:
        if value := request.headers.get(header):
            return value
    return "agent"


def _memory_actor(app: FastAPI, request: Request) -> str:
    """The memory-store actor key the agent writes under for this viewer.

    runtime/adapter.py sends ``input.actor`` (the raw viewer from ``_request_actor``) and, under
    request-user auth, the adapter namespaces it by the authenticated principal. Memory reads must use
    that same key, or the panel lists nothing while the agent's recall still finds the entries.
    """
    actor = _request_actor(request)
    if not app.auth_policy.requires_user:
        return actor
    auth = RequestAuthContext.from_headers(request.headers)
    try:
        return auth.namespace("actor", actor)
    finally:
        auth.close()


def _request_session_id(request: Request) -> str:
    """Read the chat session from the session_id query parameter that demoUrl() sends."""
    session_id = request.query_params.get("session_id")
    if not session_id:
        raise HTTPException(status_code=400, detail="session_id is required")
    return str(session_id)


def _is_deployed() -> bool:
    app_url = os.getenv("DATABRICKS_APP_URL", "")
    is_local = app_url.startswith(("http://localhost", "http://127.0.0.1"))
    return bool(os.getenv("DATABRICKS_APP_NAME")) and not is_local


# Tracing turns on only with both a destination and an experiment, mirroring
# the runtime tracing setup so the UI card matches what the agent actually does.
_TRACING_DESTINATION_VARS = ("MLFLOW_TRACKING_URI", "MLFLOW_TRACING_DESTINATION")


@lru_cache(maxsize=1)
def _workspace_host() -> str:
    """Best-effort workspace host for building MLflow links; never raises.

    Cached because building a WorkspaceClient blocks on auth, and the async config route calls this
    on every page load.
    """
    try:
        host = workspace_client().config.host or ""
    except Exception:  # noqa: BLE001 - host is best-effort; a failure must not break the config route
        host = os.getenv("DATABRICKS_HOST", "")
    return host.rstrip("/")


def _tracing() -> dict:
    """Whether MLflow tracing is configured, plus a best-effort link to its experiment."""
    destination = ""
    for var in _TRACING_DESTINATION_VARS:
        if value := os.getenv(var):
            destination = value
            break
    experiment_id = os.getenv("MLFLOW_EXPERIMENT_ID", "").strip()
    experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME", "").strip()
    enabled = bool(destination) and bool(experiment_id or experiment_name)
    url: str | None = None
    if enabled:
        if destination.startswith(("http://", "https://")) and "databricks" not in destination:
            # A local OSS MLflow server: link into its own UI.
            base = destination.rstrip("/")
            url = f"{base}/#/experiments/{experiment_id}" if experiment_id else base
        else:
            host = _workspace_host()
            if host:
                url = (
                    f"{host}/ml/experiments/{experiment_id}"
                    if experiment_id
                    else f"{host}/ml/experiments"
                )
    return {"enabled": enabled, "experiment_id": experiment_id or None, "url": url}


def _default_model() -> str:
    """The agent's configured default endpoint (``agent.agent.MODEL``), imported lazily.

    Imported inside the function, not at module load, so the light UI import path doesn't pull in the
    agent stack (matching ``_checkpoint_history`` below).
    """
    from agent.agent import MODEL

    return MODEL


def _rank_models(default: str, names: list[str]) -> list[str]:
    """Pin the default first, then every remaining gateway model, without duplicates."""
    ordered = [default, *sorted(n for n in names if n != default)]
    seen: set[str] = set()
    return [n for n in ordered if not (n in seen or seen.add(n))]


def _discover_chat_models() -> list[str]:
    """The AI Gateway chat models for the picker: default first, then every listed model.

    Best-effort: if listing fails (missing permission, repeated transient errors), fall back to just
    the default so the picker still works. The default is always present and first.
    """
    default = _default_model()
    try:
        names = list_ai_gateway_model_services(workspace_client())
    except Exception:  # noqa: BLE001 - a broken listing must not break the whole config endpoint
        names = []
    return _rank_models(default, names)


# The framework this overlay's agent.toml declares; load_tools rejects a manifest for another one.
_FRAMEWORK = "langgraph"
# Readable type names for the agent.toml [[tools]] kinds, shown as badges in the Tools pane.
_TOOL_LABELS = {
    "mcp": "MCP service",
    "uc_function": "UC function",
    "genie_one": "Genie One",
    "genie_agent": "Genie Agent",
    "sandbox": "Sandbox",
}
# The `agentbricks tools add` recipes the Tools pane offers to copy (the ones
# `agentbricks tools list` prints), plus the command that discovers more MCP services.
_ADD_COMMANDS = (
    {
        "kind": "mcp",
        "label": "Managed MCP service",
        "command": "agentbricks tools add mcp system.ai.web_search",
    },
    {
        "kind": "uc-function",
        "label": "Unity Catalog function",
        "command": "agentbricks tools add uc-function catalog.schema.function",
    },
    {"kind": "genie-one", "label": "Genie One", "command": "agentbricks tools add genie-one"},
    {
        "kind": "genie-agent",
        "label": "Genie Agent",
        "command": "agentbricks tools add genie-agent SPACE_ID",
    },
    {
        "kind": "sandbox",
        "label": "Sandbox",
        "command": "agentbricks tools add sandbox",
    },
    {
        "kind": "discover",
        "label": "Find more MCP services",
        "command": "agentbricks tools list --kind mcp",
    },
)


def _connected_tools() -> list[dict[str, str]]:
    """The managed ``[[tools]]`` bindings in agent.toml, in manifest order.

    Uses the same parser the adapters use, re-reading agent.toml on every call so a binding added or
    removed with ``agentbricks tools add``/``remove`` shows up without restarting the app.
    """
    from databricks_agentkit.runtime.tool_manifest import load_tools

    connected = []
    for tool in load_tools(expected_framework=_FRAMEWORK):
        if tool.kind == "sandbox":
            source = ", ".join(f"{scope.kind}:{scope.value}" for scope in tool.downscope)
            source = source or tool.service or ""
        else:
            source = tool.service or tool.function or tool.space_id or ""
        connected.append(
            {
                "id": tool.id,
                "kind": tool.kind,
                "label": _TOOL_LABELS.get(tool.kind, tool.kind),
                "source": source,
                # Unset auth runs as the app, matching the adapters' `tool.auth or "app"`.
                "auth": tool.auth or "app",
            }
        )
    return connected


def _local_tools() -> list[dict[str, str]]:
    """The Python tools the agent is built with (``agent.tools.all_tools()``), imported lazily."""
    from agent.tools import all_tools

    local = []
    for tool in all_tools():
        lines = (getattr(tool, "description", "") or "").strip().splitlines()
        local.append({"name": tool.name, "description": lines[0].strip() if lines else ""})
    return local


def _tools() -> dict[str, Any]:
    """The Tools pane payload. Each section fails on its own so one bad source can't hide the rest."""
    errors: list[dict[str, str]] = []
    try:
        connected = _connected_tools()
    except Exception as exc:  # noqa: BLE001 - surface a bad agent.toml in the pane, not as a 500
        connected = []
        errors.append({"section": "connected", "message": str(exc)})
    try:
        local = _local_tools()
    except Exception as exc:  # noqa: BLE001 - surface a broken agent.tools import in the pane
        local = []
        errors.append({"section": "local", "message": f"Could not load agent.tools: {exc}"})
    return {
        "connected": connected,
        "local": local,
        "add_commands": [dict(command) for command in _ADD_COMMANDS],
        "errors": errors,
    }


@contextmanager
def _timed(label: str, **fields: Any):
    """TEMPORARY latency instrumentation: prints one [timing] line per block, tagged with the replica."""
    start = time.perf_counter()
    try:
        yield
    finally:
        extra = " ".join(f"{k}={v}" for k, v in fields.items())
        print(
            f"[timing] {label} ms={(time.perf_counter() - start) * 1000:.0f} "
            f"instance={_INSTANCE_ID} pid={os.getpid()} {extra}",
            flush=True,
        )


class _ManagedStateClient:
    def __init__(self) -> None:
        with _timed("state_client.init"):
            self._workspace = workspace_client()
        # TEMPORARY: force credential resolution here so auth cost is separated from the store call.
        try:
            with _timed("state_client.authenticate"):
                self._workspace.config.authenticate()
        except Exception as exc:  # noqa: BLE001 - instrumentation must not change behavior
            print(f"[timing] state_client.authenticate failed: {type(exc).__name__}", flush=True)

    def _do(
        self,
        method: str,
        path: str,
        *,
        query: dict[str, Any] | None = None,
        body: dict[str, Any] | None = None,
    ) -> dict:
        result = self._workspace.api_client.do(method, path, query=query, body=body)
        if not isinstance(result, dict):
            raise RuntimeError(
                f"Expected an object response from {path}, got {type(result).__name__}"
            )
        return result

    def create_memory_entry(self, actor: str, request: MemoryEntryRequest, session_id: str) -> dict:
        body = {
            "actor_id": actor,
            "path": request.path,
            "content": request.content,
            "session_id": session_id,
        }
        if request.description:
            body["description"] = request.description
        return self._do("POST", f"{_AGENTS_API}/memory-stores/{_memory_store()}/entries", body=body)

    def list_memory_entries(self, actor: str, path_prefix: str | None = None) -> dict:
        query = {"actor_id": actor, "page_size": 100}
        if path_prefix:
            query["path_prefix"] = path_prefix
        return self._do(
            "GET", f"{_AGENTS_API}/memory-stores/{_memory_store()}/entries", query=query
        )

    def search_memory_entries(self, actor: str, request: MemorySearchRequest) -> dict:
        return self._do(
            "POST",
            f"{_AGENTS_API}/memory-stores/{_memory_store()}/entries:search",
            body={
                "actor_id": actor,
                "query": request.query,
                "limit": request.limit,
            },
        )

    def ensure_session(self, actor: str, session_id: str) -> dict:
        try:
            return self._do(
                "POST",
                f"{_AGENTS_API}/session-stores/{_session_store()}/sessions",
                query={"session_id": session_id},
                body={
                    "actor_id": actor,
                    "metadata": {"client": "agentbricks-demo-ui"},
                },
            )
        except Exception as exc:
            code = str(getattr(exc, "error_code", "")).upper()
            already_exists = code in {"ALREADY_EXISTS", "RESOURCE_ALREADY_EXISTS"}
            if not already_exists and "already exists" not in str(exc).lower():
                raise
            return self._do(
                "GET",
                f"{_AGENTS_API}/session-stores/{_session_store()}/sessions/{session_id}",
            )

    def get_session(self, session_id: str) -> dict:
        return self._do(
            "GET",
            f"{_AGENTS_API}/session-stores/{_session_store()}/sessions/{session_id}",
        )

    def list_sessions(self, actor: str) -> dict:
        return self._do(
            "GET",
            f"{_AGENTS_API}/session-stores/{_session_store()}/sessions",
            query={
                "filter": f"actor_id = {json.dumps(actor)}",
                "order_by": "last_activity_time desc",
                "page_size": 50,
            },
        )

    def append_session_items(self, session_id: str, items: list[dict[str, Any]]) -> dict:
        return self._do(
            "POST",
            f"{_AGENTS_API}/session-stores/{_session_store()}/sessions/{session_id}/items:append",
            body={"items": [{"data": item} for item in items]},
        )

    def list_session_items(self, session_id: str) -> dict:
        return self._do(
            "GET",
            f"{_AGENTS_API}/session-stores/{_session_store()}/sessions/{session_id}/items",
            query={"order_by": "create_time asc", "page_size": 100},
        )


@lru_cache(maxsize=1)
def _state_client() -> _ManagedStateClient:
    return _ManagedStateClient()


async def _managed_call(operation, *args):
    try:
        return await asyncio.to_thread(operation, *args)
    except HTTPException:
        raise
    except Exception as exc:
        code = getattr(exc, "error_code", None)
        detail = f"{code}: {exc}" if code else str(exc)
        raise HTTPException(status_code=502, detail=detail) from exc


def _require_memory() -> None:
    if not _memory_store():
        raise HTTPException(
            status_code=503,
            detail="No memory store configured. Run `agentbricks memory bind <store>`.",
        )


def _require_session() -> None:
    if not _session_store():
        raise HTTPException(
            status_code=503,
            detail="No session store configured. Run `agentbricks sessions bind <store>`.",
        )


async def _checkpoint_history(session_id: str, actor: str) -> dict[str, Any]:
    from databricks_agentkit.langgraph import read_history
    from databricks_agentkit.langgraph.session_store import checkpointer

    # TEMPORARY: split the first-call saver construction from the store read.
    with _timed("items.saver_init", session=session_id):
        await asyncio.to_thread(checkpointer)
    with _timed("items.read_history", session=session_id) as _:
        result = await read_history(session_id, actor)
    print(
        f"[timing] items.result session={session_id} items={len(result.get('session_items', []))}",
        flush=True,
    )
    return result


def _chat_sessions(result: dict[str, Any]) -> list[dict[str, Any]]:
    sessions = []
    for session in result.get("sessions", []):
        if not isinstance(session, dict):
            continue
        metadata = session.get("metadata")
        metadata = metadata if isinstance(metadata, dict) else {}
        if metadata.get("public_session_id"):
            continue
        sessions.append(session)
    return sessions


def _chat_session_items(result: dict[str, Any]) -> dict[str, Any]:
    items = []
    for item in result.get("session_items", []):
        if not isinstance(item, dict):
            continue
        data = item.get("data")
        if not isinstance(data, dict) or data.get("event_type") or "content" not in data:
            continue
        role = str(data.get("role") or data.get("type") or "").lower()
        if role in _MESSAGE_ROLES:
            items.append(item)
    return {**result, "session_items": items}


def _content_text(content: Any) -> str:
    """Plain text of a stored message: a string, or the text parts of a content-block list."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(part.get("text") or "")
            if isinstance(part, dict)
            else str(part)
            for part in content
            if not isinstance(part, dict) or part.get("type") in (None, "text", "input_text", "output_text")
        )
    return ""


@lru_cache(maxsize=1)
def _checkpoint_serde():
    """LangGraph's serializer for the msgpack blobs the Session Store keeps for checkpoint writes."""
    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

    return JsonPlusSerializer()


def _decode_store_messages(value: Any) -> list[dict[str, Any]]:
    """The chat messages inside one checkpoint ``writes`` value (``{"type": ..., "data": base64 msgpack}``)."""
    if not isinstance(value, dict):
        return []
    try:
        decoded = _checkpoint_serde().loads_typed(
            (str(value["type"]), base64.b64decode(value["data"]))
        )
    except Exception:  # noqa: BLE001 - one undecodable write must not hide the rest of the transcript
        return []
    messages = []
    for message in decoded if isinstance(decoded, list) else [decoded]:
        if isinstance(message, dict):
            messages.append(message)
        elif hasattr(message, "model_dump"):
            messages.append(message.model_dump())
    return messages


def _transcript_messages(items: list[Any]) -> list[dict[str, Any]]:
    """Chat messages from Session Store items, in order.

    The store keeps LangGraph checkpoint fragments. Plain message items are used as stored; the
    ``messages`` channel of each ``writes`` fragment is decoded so the transcript text is readable.
    """
    messages: list[dict[str, Any]] = []
    for item in items:
        data = item.get("data") if isinstance(item, dict) else None
        if not isinstance(data, dict):
            continue
        if data.get("event_type") == "writes":
            for write in data.get("writes") or []:
                if isinstance(write, dict) and write.get("channel") == "messages":
                    messages.extend(_decode_store_messages(write.get("value")))
        elif not data.get("event_type") and "content" in data:
            role = str(data.get("role") or data.get("type") or "").lower()
            if role in _MESSAGE_ROLES:
                messages.append(data)
    return messages


_GENIE_BLOCK = re.compile(r"```genie-viz.*?```", re.DOTALL)


def _session_digest(client: _ManagedStateClient, session_id: str, last_activity: str | None) -> dict:
    """A session's title (its first user message), latest reply (preview) and searchable text, cached per activity time."""
    key = (session_id, str(last_activity or ""))
    if key in _DIGEST_CACHE:
        _DIGEST_CACHE.move_to_end(key)
        return _DIGEST_CACHE[key]
    messages = _transcript_messages(client.list_session_items(session_id).get("session_items", []))
    title = ""
    preview = ""
    texts: list[str] = []
    for message in messages:
        text = _content_text(message.get("content")).strip()
        if not text:
            continue
        role = str(message.get("role") or message.get("type") or "").lower()
        if not title and role in {"user", "human"}:
            title = " ".join(text.split())[:80]
        if role in {"assistant", "ai"}:
            # Genie result blocks are structured data, not prose; the preview is the words only.
            prose = _GENIE_BLOCK.sub(" ", text)
            if prose.strip():
                preview = " ".join(prose.split())[:140]
        texts.append(text)
    digest = {"title": title, "preview": preview, "text": "\n".join(texts)}
    _DIGEST_CACHE[key] = digest
    while len(_DIGEST_CACHE) > _DIGEST_CACHE_LIMIT:
        _DIGEST_CACHE.popitem(last=False)
    return digest


def _snippet(text: str, needle: str) -> str:
    """A short window of ``text`` around the first occurrence of ``needle`` (case-insensitive)."""
    at = text.lower().find(needle)
    start = max(0, at - 60)
    return " ".join(text[start : at + len(needle) + 90].split())


def _download_visualization(client: Any, name: str) -> bytes:
    """The rendered PNG for one Genie visualization attachment."""
    response = client.genie.download_message_attachment_visualization(name)
    return response.contents.read()


async def _warm_session_store() -> None:
    """Open the Session Store connection and the checkpointer before the first chat request.

    Each replica otherwise pays the first store call (auth and connection setup) on a user's request.
    Best-effort: a failure here must not stop the app from starting; requests will retry on their own.
    """
    if not _session_store():
        return
    from databricks_agentkit.langgraph.session_store import checkpointer

    try:
        await asyncio.to_thread(checkpointer)
        await asyncio.to_thread(_state_client().list_sessions, "agentbricks-warmup")
    except Exception as exc:  # noqa: BLE001 - warm-up is an optimization only
        print(f"[timing] warmup.failed {type(exc).__name__}", flush=True)


def install_ui(app: FastAPI) -> None:
    """Mount the Agent Bricks UI and its runtime control endpoints."""
    app.mount("/ui-assets", StaticFiles(directory=_UI_ROOT), name="agentbricks-demo-ui-assets")
    app.router.add_event_handler("startup", _warm_session_store)

    @app.middleware("http")
    async def disable_ui_caching(request: Request, call_next):
        response = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/ui-assets/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(_UI_ROOT / "index.html")

    @app.get("/api/ui/config", include_in_schema=False)
    async def ui_config(request: Request) -> dict:
        actor = _request_actor(request)
        memory_store = _memory_store()
        session_store = _session_store()
        default_model = _default_model()
        runtime_store_persistent = runtime_store_is_persistent_environment()
        runtime_store_mode = (
            "Runtime Store" if runtime_store_persistent else "In-process Runtime Store"
        )
        return {
            "session_id": _request_session_id(request),
            "instance_id": _INSTANCE_ID,
            "viewer": actor if actor != "agent" else "Local developer",
            "deployed": _is_deployed(),
            "models": {"default": default_model, "available": [default_model]},
            "streaming": {
                "enabled": True,
                "transport": "Server-sent events",
                "persistent": runtime_store_persistent,
                "mode": runtime_store_mode,
            },
            "background": {
                "enabled": True,
                "persistent": runtime_store_persistent,
                "mode": runtime_store_mode,
            },
            "session": {
                "durable": bool(session_store),
                "managed": bool(session_store),
                "history": True,
                "mode": "Managed Session Store" if session_store else "In-process checkpointer",
                "store": session_store or None,
                "actor": actor,
            },
            "memory": {
                "enabled": bool(memory_store),
                "store": f"memory-stores/{memory_store}" if memory_store else None,
                "actor": actor,
            },
            "tracing": _tracing(),
        }

    @app.get("/api/demo/models", include_in_schema=False)
    async def demo_models() -> dict:
        # Model discovery can take several seconds in a large workspace. Keep it separate from the
        # runtime config so the rest of the UI becomes interactive immediately.
        available_models = await asyncio.to_thread(_discover_chat_models)
        return {"default": _default_model(), "available": available_models}

    @app.get("/api/demo/tools", include_in_schema=False)
    async def demo_tools() -> dict:
        return await asyncio.to_thread(_tools)

    @app.post("/api/demo/memory/entries", include_in_schema=False)
    async def create_memory_entry(request: Request, payload: MemoryEntryRequest) -> dict:
        _require_memory()
        return await _managed_call(
            _state_client().create_memory_entry,
            _memory_actor(app, request),
            payload,
            _request_session_id(request),
        )

    @app.get("/api/demo/memory/entries", include_in_schema=False)
    async def list_memory_entries(
        request: Request,
        path_prefix: str | None = Query(default=None),
    ) -> dict:
        # Always the signed-in viewer. Another actor's memories are never readable through this route.
        _require_memory()
        return await _managed_call(
            _state_client().list_memory_entries, _memory_actor(app, request), path_prefix
        )

    @app.post("/api/demo/memory/search", include_in_schema=False)
    async def search_memory_entries(request: Request, payload: MemorySearchRequest) -> dict:
        # Always the signed-in viewer; the request body cannot name another actor.
        _require_memory()
        return await _managed_call(
            _state_client().search_memory_entries, _memory_actor(app, request), payload
        )

    @app.post("/api/demo/sessions", include_in_schema=False)
    async def ensure_session(request: Request) -> dict:
        _require_session()
        return await _managed_call(
            _state_client().ensure_session,
            _request_actor(request),
            _request_session_id(request),
        )

    @app.get("/api/demo/sessions", include_in_schema=False)
    async def list_sessions(request: Request) -> dict:
        session_id = _request_session_id(request)
        actor = _request_actor(request)
        if not _session_store():
            return {
                "sessions": [
                    {
                        "session_id": session_id,
                        "actor_id": actor,
                        "metadata": {"client": "agentbricks-demo-ui-local"},
                    }
                ],
                "current_session_id": session_id,
                "managed": False,
            }
        with _timed("sessions.list"):
            result = await _managed_call(_state_client().list_sessions, actor)
        return {
            **result,
            "sessions": _chat_sessions(result),
            "current_session_id": session_id,
            "managed": True,
        }

    @app.get("/api/demo/sessions/search", include_in_schema=False)
    async def search_sessions(
        request: Request, q: str = Query(default="", max_length=200)
    ) -> dict:
        """Chat history with titles, and transcript search across the viewer's sessions.

        Sessions are listed newest first (capped); titles come from each session's first user message.
        A non-empty ``q`` keeps only sessions whose transcript or ID contains it, with a snippet.
        """
        session_id = _request_session_id(request)
        if not _session_store():
            return {"sessions": [], "current_session_id": session_id, "managed": False, "query": q}
        actor = _request_actor(request)
        with _timed("search.list"):
            listing = await _managed_call(_state_client().list_sessions, actor)
        sessions = _chat_sessions(listing)[:_SEARCH_SESSION_LIMIT]
        semaphore = asyncio.Semaphore(_DIGEST_CONCURRENCY)
        # Under request-user auth the transcript lives under the viewer's private session key, exactly as
        # /api/demo/session/items reads it. The public session record holds no messages.
        auth = RequestAuthContext.from_headers(request.headers) if app.auth_policy.requires_user else None
        try:

            async def digest_for(session: dict) -> dict:
                public_id = session.get("session_id", "")
                key = auth.namespace("session", public_id) if auth else public_id
                async with semaphore:
                    try:
                        return await _managed_call(
                            _session_digest,
                            _state_client(),
                            key,
                            session.get("last_activity_time"),
                        )
                    except HTTPException:
                        # One unreadable transcript should not hide the rest of the history.
                        return {"title": "", "preview": "", "text": ""}

            with _timed("search.digests", sessions=len(sessions)):
                digests = await asyncio.gather(*(digest_for(session) for session in sessions))
        finally:
            if auth:
                auth.close()
        needle = q.strip().lower()
        results = []
        for session, digest in zip(sessions, digests, strict=True):
            snippet = ""
            if needle:
                if needle in digest["text"].lower():
                    snippet = _snippet(digest["text"], needle)
                elif needle not in str(session.get("session_id", "")).lower():
                    continue
            results.append(
                {
                    "session_id": session.get("session_id"),
                    "actor_id": session.get("actor_id"),
                    "title": digest["title"],
                    "preview": digest["preview"],
                    "snippet": snippet,
                    "create_time": session.get("create_time"),
                    "last_activity_time": session.get("last_activity_time"),
                }
            )
        return {
            "sessions": results,
            "current_session_id": session_id,
            "managed": True,
            "query": q,
        }

    @app.get("/api/demo/genie/visualization", include_in_schema=False)
    async def genie_visualization(
        request: Request,
        space_id: str = Query(pattern=_GENIE_ID),
        conversation_id: str = Query(pattern=_GENIE_ID),
        message_id: str = Query(pattern=_GENIE_ID),
        attachment_id: str = Query(pattern=_GENIE_ID),
    ) -> Response:
        """The PNG Genie rendered for a visualization attachment, fetched as the signed-in user when
        the app requires request-user authorization (Genie runs queries with the caller's permissions)."""
        name = (
            f"spaces/{space_id}/conversations/{conversation_id}"
            f"/messages/{message_id}/attachments/{attachment_id}"
        )
        if app.auth_policy.requires_user:
            auth = RequestAuthContext.from_headers(request.headers)
            try:
                image = await _managed_call(
                    _download_visualization, auth.client_for("user"), name
                )
            finally:
                auth.close()
        else:
            image = await _managed_call(_download_visualization, workspace_client(), name)
        return Response(
            content=image,
            media_type="image/png",
            headers={"Cache-Control": "private, max-age=3600"},
        )

    @app.post("/api/demo/sessions/{session_id}/open", include_in_schema=False)
    async def open_session(request: Request, session_id: str) -> JSONResponse:
        _require_session()
        session = await _managed_call(_state_client().get_session, session_id)
        if session.get("actor_id") != _request_actor(request):
            raise HTTPException(status_code=403, detail="Session belongs to another actor.")
        return JSONResponse(
            {
                "session_id": session_id,
                "previous_session_id": _request_session_id(request),
                "managed": True,
            }
        )

    @app.get("/api/demo/session", include_in_schema=False)
    async def get_session(request: Request) -> dict:
        _require_session()
        return await _managed_call(_state_client().get_session, _request_session_id(request))

    @app.post("/api/demo/session/items", include_in_schema=False)
    async def append_session_items(request: Request, payload: SessionItemsRequest) -> dict:
        _require_session()
        return await _managed_call(
            _state_client().append_session_items,
            _request_session_id(request),
            payload.items,
        )

    @app.get("/api/demo/session/items", include_in_schema=False)
    async def list_session_items(request: Request) -> dict:
        session_id = _request_session_id(request)
        actor = _request_actor(request)
        if not app.auth_policy.requires_user:
            return await _checkpoint_history(session_id, actor)

        from databricks_agentkit.runtime.auth import RequestAuthContext

        auth = RequestAuthContext.from_headers(request.headers)
        try:
            result = await _checkpoint_history(
                auth.namespace("session", session_id), auth.namespace("actor", actor)
            )
            return {**result, "session_id": session_id}
        finally:
            auth.close()

    async def _documents_scope(request: Request, session_id: str) -> str:
        """The document scope for this request.

        Under request-user auth the runtime namespaces the session ID before the chat hook sees it, so
        the scope must start from the same namespaced value. Using the raw browser session ID here
        would store uploads under a key the chat turn never reads.
        """
        if not app.auth_policy.requires_user:
            return document_scope(session_id, None)
        try:
            auth = RequestAuthContext.from_headers(request.headers)
        except AuthError as error:
            raise HTTPException(status_code=401, detail=str(error)) from error
        try:
            return document_scope(auth.namespace("session", session_id), auth)
        finally:
            auth.close()

    @app.post("/api/demo/documents", include_in_schema=False)
    async def upload_document(request: Request, file: UploadFile = File(...)) -> dict:
        session_id = _request_session_id(request)
        scope = await _documents_scope(request, session_id)
        name = file.filename or ""
        # Read one byte past the limit so an oversized upload is detected without buffering all of it.
        data = await file.read(MAX_UPLOAD_BYTES + 1)

        def parse() -> dict:
            document = parse_document(workspace_client(), name, data)
            session_documents.add(scope, document)
            return document.summary()

        try:
            return await asyncio.to_thread(parse)
        except DocumentError as error:
            raise HTTPException(status_code=error.status_code, detail=str(error)) from error
        except Exception as error:  # noqa: BLE001 - endpoint failures are surfaced as a bad gateway
            raise HTTPException(
                status_code=502, detail=f"Could not parse the document: {error}"
            ) from error

    @app.get("/api/demo/documents", include_in_schema=False)
    async def list_documents(request: Request) -> dict:
        scope = await _documents_scope(request, _request_session_id(request))
        return {"documents": [item.summary() for item in session_documents.documents(scope)]}

    @app.delete("/api/demo/documents/{document_id}", include_in_schema=False)
    async def delete_document(request: Request, document_id: str) -> dict:
        scope = await _documents_scope(request, _request_session_id(request))
        if not session_documents.remove(scope, document_id):
            raise HTTPException(status_code=404, detail="Document not found in this chat.")
        return {"removed": document_id}
