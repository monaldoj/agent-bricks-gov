"""MCP servers to offer the agent — this is where you configure them.

Add an entry to ``MCP_SERVERS`` for each server the agent should use. ``agent.py`` calls
``discover_mcp_tools`` every turn, which connects to each server as the signed-in user (OBO) and
returns their tools. Comment out or delete an entry to remove it.

Each entry is a dict with:

    type  The kind of MCP server. One of:
            "genie-agent"  a Genie Agent (space)      id = the Genie space ID
            "ai-search"    a Vector Search index      id = "catalog.schema.index_name"
            "genie-one"    Genie One                  id = "system.ai.genie_one_mcp" (the default)
            "web-search"   web search                 id = "system.ai.web_search"    (the default)
    name  A unique name for this server, e.g. "genie-agent-1". Used in logs and tool names.
    id    The resource the server points at (see above). Optional for types with a default.
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import Any

from databricks.sdk import WorkspaceClient
from databricks_langchain import DatabricksMCPServer, DatabricksMultiServerMCPClient
from databricks_agentkit.runtime.auth import AuthError

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------------------------------
# Configure your MCP servers here.
# ---------------------------------------------------------------------------------------------------
MCP_SERVERS: list[dict[str, str]] = [
    {"type": "ai-search", "name": "ai-search", "id": "justinm.agents_lab.product_docs_vs"},
    {"type": "genie-agent", "name": "genie-agent", "id": "01f17634f62c1b3abc504f911f82c691"},
    # {"type": "genie-one", "name": "genie-one", "id": "system.ai.genie_one_mcp"},
    # {"type": "web-search", "name": "web-search", "id": "system.ai.web_search"},I'm 
]
# ---------------------------------------------------------------------------------------------------


def _vector_search_path(index: str) -> str:
    parts = index.split(".")
    if len(parts) != 3 or not all(parts):
        raise ValueError(f"ai-search id must be 'catalog.schema.index_name', got {index!r}")
    return "/api/2.0/mcp/vector-search/" + "/".join(parts)


# type -> (default id or None if required, function mapping id to the URL path on the workspace host)
_MCP_TYPES: dict[str, tuple[str | None, Callable[[str], str]]] = {
    "genie-agent": (None, lambda space_id: f"/api/2.0/mcp/genie/{space_id}"),
    "ai-search": (None, _vector_search_path),
    "genie-one": ("system.ai.genie_one_mcp", lambda svc: f"/ai-gateway/mcp-services/{svc}"),
    "web-search": ("system.ai.web_search", lambda svc: f"/ai-gateway/mcp-services/{svc}"),
}


def resource_id(spec: dict[str, Any]) -> str:
    """The resource ``spec`` points at: its ``id``, or the type's default when ``id`` is omitted."""
    default_id = _MCP_TYPES.get(spec.get("type"), (None, None))[0]
    return spec.get("id") or default_id or ""


def _server_url(host: str, spec: dict[str, Any]) -> str:
    kind = spec.get("type")
    if kind not in _MCP_TYPES:
        raise ValueError(
            f"MCP server {spec.get('name')!r} has unknown type {kind!r}; "
            f"expected one of {sorted(_MCP_TYPES)}"
        )
    default_id, path_for = _MCP_TYPES[kind]
    resource_id = spec.get("id") or default_id
    if not resource_id:
        raise ValueError(f"MCP server {spec.get('name')!r} (type {kind!r}) needs an 'id'")
    return host.rstrip("/") + path_for(resource_id)


def _validate(specs: list[dict[str, Any]]) -> None:
    seen: set[str] = set()
    for spec in specs:
        name = spec.get("name")
        if not name:
            raise ValueError(f"MCP server entry is missing a 'name': {spec!r}")
        if name in seen:
            raise ValueError(f"Duplicate MCP server name {name!r}; names must be unique")
        seen.add(name)


# MCP discovery is a network round trip to each server and fails intermittently. The package hides the
# underlying error behind "Could not discover configured MCP tools", so retry with backoff before failing.
_DISCOVERY_ATTEMPTS = 3
_DISCOVERY_BACKOFF_SECONDS = 0.75


async def discover_with_retries(label: str, discover: Callable[[], Awaitable[list]]) -> list:
    """Run one MCP tool discovery, retrying transient failures.

    Authorization errors (a missing or rejected signed-in user credential) are not transient and are raised
    immediately.
    """
    for attempt in range(1, _DISCOVERY_ATTEMPTS + 1):
        try:
            return await discover()
        except AuthError as error:
            if getattr(error, "code", "") != "MCP_TOOL_FAILED" or attempt == _DISCOVERY_ATTEMPTS:
                raise
            failure: Exception = error
        except Exception as error:  # noqa: BLE001 - any transport failure is retried, then surfaced
            if attempt == _DISCOVERY_ATTEMPTS:
                raise
            failure = error
        logger.warning(
            "MCP tool discovery for %s failed (attempt %d of %d): %s",
            label,
            attempt,
            _DISCOVERY_ATTEMPTS,
            failure,
        )
        await asyncio.sleep(_DISCOVERY_BACKOFF_SECONDS * attempt)
    raise AssertionError("unreachable")


async def discover_mcp_tools(
    workspace: WorkspaceClient, servers: list[dict[str, Any]] | None = None
) -> list:
    """Connect to every server in ``servers`` (default ``MCP_SERVERS``) and return all their tools.

    ``workspace`` is the client each server authenticates with — the signed-in user's client for
    on-behalf-of-user access, or the app's client when there is no request user (local dev).
    Servers are discovered concurrently; any server that still fails after retries fails the turn.
    """
    specs = MCP_SERVERS if servers is None else servers
    _validate(specs)
    host = workspace.config.host

    async def discover_one(spec: dict[str, Any]) -> list:
        client = DatabricksMultiServerMCPClient([
            DatabricksMCPServer(
                name=spec["name"],
                url=_server_url(host, spec),
                workspace_client=workspace,
            ),
        ])
        return await discover_with_retries(spec["name"], client.get_tools)

    results = await asyncio.gather(*(discover_one(spec) for spec in specs))
    return [tool for tools in results for tool in tools]
