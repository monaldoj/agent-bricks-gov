import asyncio
import json
import logging
import os
from collections.abc import AsyncGenerator, Awaitable, Callable
from functools import lru_cache
from typing import Any

from databricks.sdk import WorkspaceClient
from databricks_langchain import ChatDatabricks
from databricks_langchain import DatabricksMCPServer, DatabricksMultiServerMCPClient
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain.agents.middleware.human_in_the_loop import HITLResponse
from langgraph.types import Command
from pydantic import TypeAdapter, ValidationError

from agent.mcps import build_mcp_servers

# Importing the tools package auto-registers every tool module.
from agent.tools import all_tools
from databricks_agentkit import workspace_client, workspace_headers
from databricks_agentkit.langgraph import (
    checkpointer,
    configure_tracing,
    genie_tools,
    mcp_tools,
    memory_tools,
    start_trace,
    thread_config,
)
from databricks_agentkit.langgraph.session_store import (
    invocation_id_from_metadata,
    invocation_metadata,
)
from databricks_agentkit.runtime.auth import AuthError
from databricks_agentkit.runtime.tool_manifest import resolve_model_service

from agent.genie_tools import visualizing_genie_tools
from agent.genie_viz import GenieVizMiddleware, RowFetcher
from agent.tools.plot_chart import plot_chart

logger = logging.getLogger(__name__)

# MCP discovery is a network round trip to each server and fails intermittently. The package hides the
# underlying error behind "Could not discover configured MCP tools", so retry with backoff before failing.
_DISCOVERY_ATTEMPTS = 3
_DISCOVERY_BACKOFF_SECONDS = 0.75


async def _discover_with_retries(label: str, discover: Callable[[], Awaitable[list]]) -> list:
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

# A Unity Catalog AI Gateway model service, served from the `system.ai` schema and queried through
# the gateway (see `use_ai_gateway=True` below). Swap for any `system.ai.*` model service your
# workspace exposes — the demo chat app's picker lists what's available.
# `agentbricks experimental models bind` swaps this for a model service you own (wired in by `agentbricks deploy`
# as AGENT_MODEL_SERVICE_AGENT), so `agentbricks experimental models upgrade` can change the model without a code
# change.
# MODEL = resolve_model_service() or "system.ai.claude-sonnet-4-5"

MODEL = resolve_model_service() or "system.ai.claude-sonnet-5"

SYSTEM_PROMPT = """You answer questions about the signed-in user's data by calling the Genie tools you are given.
Genie runs each query as this user, so a permission error is a real answer: report it and do not work around it.

Genie tools
- Each configured Genie space has tools that share a prefix: <prefix>_ask, <prefix>_poll and
  <prefix>_query_result. Call _ask with the question and keep the conversation_id and message_id it returns.
- If a reply has timed_out set, call _poll with those IDs. Never resubmit a question that already has a message ID.
- To read rows, call _query_result with the conversation_id, message_id and a query attachment's attachment_id.
  Check status before you interpret rows. If truncated is true, say the result was cut short.
- When you state a number, name the metric and say which Genie answer it came from.

Long-term memory (remember, recall, forget, list_memories)
- At the start of a data question, call recall for the user's preferred metrics, business terms and recurring
  filters, and apply what it returns.
- Save only what the user says about how they work, filed under these topics: preferred-metrics, domain-terms,
  recurring-filters, user-preferences. Never store row data, customer details or credentials.
- Call forget when the user asks you to, or when a remembered fact is no longer true.

Structured results
- When Genie returns query results or chart metadata, write a short explanation of what the data shows.
  Do not repeat the rows and do not write JSON. The runtime attaches the SQL, rows, IDs and chart metadata
  to your reply as a fenced genie-viz block.

Charts
- When the user asks for a chart, graph, plot or visualization, call plot_chart with the data you have.
  It works with or without Genie. Pass only values you have actually read; never invent numbers.
- The chart appears below your reply in the same interactive view as Genie charts. Describe what it shows
  in a short explanation. Do not write JSON or repeat the rows.
"""


# Tools that require human approval before they run. Map a tool name to True to allow every decision
# (approve / edit / reject / respond), or to a config dict to restrict them (see HumanInTheLoopMiddleware).
# When a listed tool is about to run, the agent pauses and emits an `interrupt` event; the client
# resumes by sending `resume` with the same session id. Empty this dict to disable approval gating.
REQUIRE_APPROVAL = {"send_message": True}


_CONTENT_BLOCK_TYPES = {"text", "reasoning", "thinking", "redacted_thinking", "refusal"}


def _restore_content_blocks(message: Any) -> None:
    """Replace databricks_langchain's JSON-encoded block list with its visible text, in place.

    For models that return reasoning blocks (e.g. Claude Opus), databricks_langchain serializes the whole
    content list into a plain string, which would reach the chat UI as raw JSON. Only that case is
    handled: content that is exactly a JSON list of known block types is reduced to its text blocks.
    Anything else, including ordinary answer text, is left alone.

    Reasoning blocks are dropped rather than kept as list content. Opus returns them with empty thinking
    text, and Anthropic rejects a thinking block with no thinking text when it is sent back in history
    ("each thinking block must contain thinking"). Keeping them also mixes lists and strings across
    streamed chunks, which the endpoint rejects. Every chunk therefore stays a plain string.
    """
    content = getattr(message, "content", None)
    if not isinstance(content, str) or not content.startswith("["):
        return
    try:
        blocks = json.loads(content)
    except ValueError:
        return
    if not (
        isinstance(blocks, list)
        and blocks
        and all(isinstance(b, dict) and b.get("type") in _CONTENT_BLOCK_TYPES for b in blocks)
    ):
        return
    message.content = "".join(
        b.get("text") or ""
        for b in blocks
        if b.get("type") == "text" and isinstance(b.get("text"), str)
    )


class _RoutedChatDatabricks(ChatDatabricks):
    """Forward account-host workspace routing to the underlying OpenAI clients."""

    def _get_client_kwargs(self) -> dict[str, Any]:
        kwargs = super()._get_client_kwargs()
        if headers := workspace_headers():
            kwargs["default_headers"] = headers
        return kwargs

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        result = super()._generate(messages, stop, run_manager, **kwargs)
        for generation in result.generations:
            _restore_content_blocks(generation.message)
        return result

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        result = await super()._agenerate(messages, stop, run_manager, **kwargs)
        for generation in result.generations:
            _restore_content_blocks(generation.message)
        return result

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        for chunk in super()._stream(messages, stop, run_manager, **kwargs):
            _restore_content_blocks(chunk.message)
            yield chunk

    async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
        async for chunk in super()._astream(messages, stop, run_manager, **kwargs):
            _restore_content_blocks(chunk.message)
            yield chunk


@lru_cache(maxsize=1)
def _app_workspace_client() -> WorkspaceClient:
    """The App's own client, shared across turns.

    Constructing a WorkspaceClient resolves auth with blocking network calls (and, locally, a
    `databricks auth token` subprocess). Doing that per turn inside the async graph builder stalls
    every request on the event loop; the SDK refreshes tokens itself, so one client suffices.
    """
    return workspace_client()


def _chat_model(endpoint: str, workspace: WorkspaceClient) -> _RoutedChatDatabricks:
    """The AI Gateway chat model for one ``system.ai.*`` model service.

    ``workspace`` is the client the model call authenticates with: the signed-in user's client for
    on-behalf-of-user calls, or the app's client when there is no request user (local dev).

    OpenAI GPT models reject function tools on the chat-completions route ("use /v1/responses"), and
    the agent always binds tools, so they go through the Responses API. Other models keep chat completions.
    """
    name = endpoint.removeprefix("system.ai.").lower()
    return _RoutedChatDatabricks(
        endpoint=endpoint,
        workspace_client=workspace,
        use_ai_gateway=True,
        use_responses_api=name.startswith("gpt"),
    )

def configure() -> None:
    """Wire up global state; call once at server startup (not at import)."""
    _check_databricks_auth()
    configure_tracing()


def _check_databricks_auth() -> None:
    """Fail fast at startup with a clear message if Databricks auth isn't configured.

    Without this, a missing/invalid profile only surfaces on the first model call — as a generic SDK
    error buried in a request traceback. Resolving a WorkspaceClient here validates the same config
    the model client uses, so the failure is immediate and actionable.
    """
    try:
        _app_workspace_client()
    except Exception as e:
        profile = os.getenv("DATABRICKS_CONFIG_PROFILE")
        target = (
            f"profile {profile!r}" if profile else "the DEFAULT profile / DATABRICKS_HOST+TOKEN"
        )
        raise RuntimeError(
            f"Databricks auth is not configured — the agent can't call the model. Tried {target}.\n"
            "Fix one of:\n"
            "  • set DATABRICKS_CONFIG_PROFILE in .env to a profile from `databricks auth profiles`, or\n"
            "  • run `databricks auth login --profile <name>` to create one, or\n"
            "  • set DATABRICKS_HOST and DATABRICKS_TOKEN in .env.\n"
            f"(underlying error: {e})"
        ) from e


def _genie_row_fetcher(workspace: WorkspaceClient) -> RowFetcher:
    """Reads one Genie query attachment's statement response with the turn's workspace client."""

    def fetch(space_id: str, conversation_id: str, message_id: str, attachment_id: str) -> dict[str, Any]:
        response = workspace.genie.get_message_attachment_query_result(
            space_id, conversation_id, message_id, attachment_id
        )
        return response.as_dict().get("statement_response") or {}

    return fetch


def _system_prompt(documents: str) -> str:
    """The base prompt, plus this session's uploaded document text when there is any."""
    return f"{SYSTEM_PROMPT}\n\n{documents}" if documents else SYSTEM_PROMPT


async def create_agent_graph(
    actor: str,
    model: str | None = None,
    *,
    workspace_client_for: Callable[[str], WorkspaceClient] | None = None,
    documents: str = "",
):
    """Build the LangGraph agent: local tools + long-term-memory tools + any MCP tools.

    ``actor`` is the identity whose long-term memory the agent reads/writes; it's captured in the
    memory tools' closures (never exposed to the model).

    ``model`` selects the gateway model for this run; the chat UI passes the picker's choice and
    everything else falls back to ``MODEL``. The agent is rebuilt per turn, so the model can vary
    request to request.

    ``documents`` is the session's uploaded-document context from ``SessionDocuments.context``. It is
    added to the system prompt, not the checkpointed messages, so it lives only as long as the
    in-process store holds it.
    """

    # OBO: the user's client comes from X-Forwarded-Access-Token. DurableAgentServer reads the header
    # per request (runtime/main.py forces this on), keeps it in memory only, and hands it to
    # runtime/adapter.py as context.request_auth.client_for. Without a request user (local dev),
    # this falls back to the app client.
    user_ws = workspace_client_for('user') if workspace_client_for else _app_workspace_client()

    ai_search_client = DatabricksMultiServerMCPClient([
        DatabricksMCPServer(
            name="ai-search",
            url=f"{user_ws.config.host}/api/2.0/mcp/vector-search/justinm/agents_lab/product_docs_vs",
            workspace_client=user_ws,  # <-- user's client, not app's
        ),
    ])
    ai_search_tools = await _discover_with_retries(
        "ai-search", lambda: ai_search_client.get_tools()
    )

    genie_agent_client = DatabricksMultiServerMCPClient([
        DatabricksMCPServer(
            name="genie-agent",
            url=f"{user_ws.config.host}/api/2.0/mcp/genie/01f17634f62c1b3abc504f911f82c691",
            workspace_client=user_ws,  # <-- user's client, not app's
        ),
    ])
    genie_agent_tools = await _discover_with_retries(
        "genie-agent", lambda: genie_agent_client.get_tools()
    )

    genie_one_client = DatabricksMultiServerMCPClient([
        DatabricksMCPServer(
            name="genie-one",
            url=f"{user_ws.config.host}/ai-gateway/mcp-services/system.ai.genie_one_mcp",
            workspace_client=user_ws,  # <-- user's client, not app's
        ),
    ])
    genie_one_tools = await _discover_with_retries(
        "genie-one", lambda: genie_one_client.get_tools()
    )

    # web_search_client = DatabricksMultiServerMCPClient([
    #     DatabricksMCPServer(
    #         name="web-search",
    #         url=f"{user_ws.config.host}/ai-gateway/mcp-services/system.ai.web_search",
    #         workspace_client=user_ws,  # <-- user's client, not app's
    #     ),
    # ])
    # web_search_tools = await _discover_with_retries(
    #     "web-search", lambda: web_search_client.get_tools()
    # )

    tools = [
        *memory_tools(actor),
        *visualizing_genie_tools(workspace_client_for=workspace_client_for),
        plot_chart,
        *await _discover_with_retries(
            "configured MCP servers",
            lambda: mcp_tools(workspace_client_for=workspace_client_for),
        ),
        *ai_search_tools,
        *genie_agent_tools,
        *genie_one_tools,
        # *web_search_tools,
    ]
    # endpoint = model or MODEL
    return create_agent(
        # use_ai_gateway routes to the Unity Catalog AI Gateway, so `endpoint` is a `system.ai.*` model name.
        # model=_RoutedChatDatabricks(
        #     endpoint=endpoint, workspace_client=_app_workspace_client(), use_ai_gateway=True
        # ),
        # The model call runs as the signed-in user too (user_ws), so AI Gateway permissions are theirs.
        model=_chat_model(model or MODEL, user_ws),
        tools=tools,
        system_prompt=_system_prompt(documents),
        middleware=[GenieVizMiddleware(fetch_rows=_genie_row_fetcher(user_ws))],
        checkpointer=checkpointer(),
    )

    #mcp = await mcp_tools(build_mcp_servers(), workspace_client_for=workspace_client_for)
    #tools = [
    #    *all_tools(),
    #    *memory_tools(actor),
    #    *genie_tools(workspace_client_for=workspace_client_for),
    #    *mcp,
    #    *ai_search_tools,
    #]
    #middleware = (
    #    [HumanInTheLoopMiddleware(interrupt_on=REQUIRE_APPROVAL)] if REQUIRE_APPROVAL else []
    #)
    #endpoint = model or MODEL
    #return create_agent(
    #    # use_ai_gateway routes to the Unity Catalog AI Gateway (`<host>/ai-gateway/mlflow/v1`), so
    #    # `endpoint` is a `system.ai.*` model name rather than a serving-endpoint name.
    #    model=_RoutedChatDatabricks(
    #        endpoint=endpoint, workspace_client=_app_workspace_client(), use_ai_gateway=True
    #    ),
    #    tools=tools,
    #    middleware=middleware,
    #    checkpointer=checkpointer(),
    #)


async def recovery_input(
    agent_input: Any,
    *,
    session_id: str,
    actor: str,
    invocation_id: str,
) -> Any:
    """Return the input that should be passed to ``run_agent`` after worker loss.

    A checkpoint tagged with this invocation means LangGraph can continue by receiving ``None``.
    Otherwise recovery replays the original application input.
    """
    checkpoint = await checkpointer().aget_tuple(thread_config(session_id, actor))
    current_invocation_checkpointed = bool(
        checkpoint and invocation_id_from_metadata(checkpoint.metadata) == invocation_id
    )
    return None if current_invocation_checkpointed else agent_input


async def _validate_approval_resume(graph: Any, config: dict, agent_input: Any) -> None:
    """Reject malformed middleware decisions before LangGraph checkpoints the resume value."""
    if not isinstance(agent_input, Command) or agent_input.resume is None:
        return
    state = await graph.aget_state(config)
    pending = [item for task in state.tasks for item in task.interrupts]
    resume = agent_input.resume
    keyed = isinstance(resume, dict) and any(item.id in resume for item in pending)
    for item in pending:
        if not isinstance(item.value, dict) or "review_configs" not in item.value:
            continue  # Application-defined interrupts keep their native resume contract.
        if keyed and item.id not in resume:
            continue
        response = resume[item.id] if keyed else resume
        try:
            decisions = TypeAdapter(HITLResponse).validate_python(response)["decisions"]
        except ValidationError as error:
            raise AuthError(
                "INVALID_APPROVAL", "Invalid approval decision payload.", 400
            ) from error
        reviews = item.value["review_configs"]
        if len(decisions) != len(reviews) or any(
            decision["type"] not in review["allowed_decisions"]
            for decision, review in zip(decisions, reviews, strict=True)
        ):
            raise AuthError(
                "INVALID_APPROVAL", "Provide one allowed decision per pending tool call.", 400
            )


async def run_agent(
    agent_input: Any,
    *,
    session_id: str,
    actor: str | None = None,
    model: str | None = None,
    invocation_id: str | None = None,
    workspace_client_for: Callable[[str], WorkspaceClient] | None = None,
    documents: str = "",
    graph: Any = None,
) -> AsyncGenerator[Any, None]:
    """Run the agent and yield native LangGraph stream events.

    This is the framework-native entrypoint. It has no dependency on Agent Bricks request or context types,
    so it can be called from another server, a notebook, or a test harness.
    """
    # Each interactive resume builds tools from this request's credentials. Only graph state,
    # never the graph or its credential-bound clients, survives the approval pause.
    actor = actor or session_id
    if graph is None:
        graph = await create_agent_graph(
            actor,
            model,
            workspace_client_for=workspace_client_for,
            documents=documents,
        )
    config = thread_config(session_id, actor)
    if invocation_id:
        config["metadata"] = invocation_metadata(invocation_id)

    await _validate_approval_resume(graph, config, agent_input)

    last_update: Any = None
    with start_trace(name="invoke", inputs=agent_input, session_id=session_id) as span:
        async for event in graph.astream(
            input=agent_input,
            config=config,
            stream_mode=["updates", "messages"],
            durability="sync",
        ):
            if event[0] == "updates":
                last_update = event[1]
            yield event
        if span is not None and last_update is not None:
            span.set_outputs(last_update)







