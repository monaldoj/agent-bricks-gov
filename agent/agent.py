import json
import logging
import os
import time
from collections.abc import AsyncGenerator, Callable
from functools import lru_cache
from typing import Any

from databricks.sdk import WorkspaceClient
from databricks_langchain import ChatDatabricks
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain.agents.middleware.human_in_the_loop import HITLResponse
from langgraph.types import Command
from pydantic import TypeAdapter, ValidationError

from agent.default_model import MODEL
from agent.mcps import discover_mcp_tools, discover_with_retries
from agent.system_prompt import SYSTEM_PROMPT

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

from agent.genie_tools import visualizing_genie_tools
from agent.genie_viz import GenieVizMiddleware, MessageFetcher, RowFetcher
from agent.tools.plot_chart import plot_chart

logger = logging.getLogger(__name__)


# The Python tools (from agent/tools) the agent is built with. The UI's Tools pane lists this same
# list under "Defined in code", so add a tool here to give it to the agent and show it in the pane.
CODE_TOOLS = [plot_chart]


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
        # TEMPORARY [timing]: separates "model sent its last token" from "model stream closed".
        start = last = time.perf_counter()
        chunks = 0
        async for chunk in super()._astream(messages, stop, run_manager, **kwargs):
            _restore_content_blocks(chunk.message)
            chunks += 1
            last = time.perf_counter()
            yield chunk
        end = time.perf_counter()
        print(
            f"[timing] model.stream chunks={chunks} stream_ms={(last - start) * 1000:.0f} "
            f"close_after_last_chunk_ms={(end - last) * 1000:.0f} pid={os.getpid()}",
            flush=True,
        )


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


def _genie_message_fetcher(workspace: WorkspaceClient) -> MessageFetcher:
    """Reads one full Genie message (attachments with IDs, including viz) with the turn's workspace client."""

    def fetch(space_id: str, conversation_id: str, message_id: str) -> dict[str, Any]:
        return workspace.genie.get_message(space_id, conversation_id, message_id).as_dict()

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

    tools = [
        *memory_tools(actor),
        *visualizing_genie_tools(workspace_client_for=workspace_client_for),
        *CODE_TOOLS,
        *await discover_with_retries(
            "configured MCP servers",
            lambda: mcp_tools(workspace_client_for=workspace_client_for),
        ),
        # MCP servers listed in agent/mcps.py (MCP_SERVERS), connected as the signed-in user.
        *await discover_mcp_tools(user_ws),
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
        middleware=[
            GenieVizMiddleware(
                fetch_rows=_genie_row_fetcher(user_ws),
                fetch_message=_genie_message_fetcher(user_ws),
            )
        ],
        checkpointer=checkpointer(),
    )

    #mcp = await mcp_tools(workspace_client_for=workspace_client_for)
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
    trace_start = time.perf_counter()
    with start_trace(name="invoke", inputs=agent_input, session_id=session_id) as span:
        print(f"[timing] trace.start ms={(time.perf_counter() - trace_start) * 1000:.0f}", flush=True)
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
        trace_close = time.perf_counter()
    print(f"[timing] trace.close ms={(time.perf_counter() - trace_close) * 1000:.0f}", flush=True)







