"""Translate between Agent Bricks invocations and the framework-native agent entrypoint."""

import logging
import time
from collections.abc import AsyncGenerator, AsyncIterator
from typing import Any

from agent import agent as agent_module
from agent.agent import recovery_input, run_agent
from agent.documents import document_scope, session_documents
from langchain.messages import AIMessageChunk
from langgraph.types import Command

from databricks_agentkit import InvocationContext
from databricks_agentkit.langgraph.responses import checkpointed_messages
from databricks_agentkit.langgraph.session_store import thread_config
from databricks_agentkit.runtime.auth import AuthError

logger = logging.getLogger(__name__)

def _payload(value: Any) -> dict[str, Any]:
    if isinstance(value, list):
        return {"messages": value}
    if not isinstance(value, dict):
        raise ValueError("input must be a message list or an object")
    return value


def _session_id(context: InvocationContext) -> str:
    value = context.session_id
    if not isinstance(value, str) or not value:
        raise ValueError("session_id must be provided as a top-level invocation field")
    return value


def _actor(payload: dict[str, Any], session_id: str) -> str:
    value = payload.get("actor") or session_id
    if not isinstance(value, str) or not value:
        raise ValueError("actor must be a non-empty string")
    return value


def _agent_input(payload: dict[str, Any]) -> Any:
    if (resume := payload.get("resume")) is not None:
        return Command(resume=resume)
    messages = payload.get("messages") or []
    if not isinstance(messages, list):
        raise ValueError("messages must be a list")
    return {"messages": messages}


async def invoke(value: Any, context: InvocationContext) -> dict:
    payload = _payload(value)
    return await _invoke_agent(_agent_input(payload), payload, context)


async def recover(value: Any, context: InvocationContext) -> dict:
    payload = _payload(value)
    if getattr(context, "request_auth", None) is not None:
        raise AuthError(
            "MCP_USER_AUTH_BACKGROUND_UNSUPPORTED",
            "Request-user invocations cannot be recovered in the background.",
            400,
        )
    session_id = _session_id(context)
    actor = _actor(payload, session_id)
    agent_input = await recovery_input(
        _agent_input(payload),
        session_id=session_id,
        actor=actor,
        invocation_id=context.invocation_id,
    )
    return await _invoke_agent(agent_input, payload, context)


async def _invoke_agent(
    agent_input: Any,
    payload: dict[str, Any],
    context: InvocationContext,
) -> dict:
    session_id = _session_id(context)
    actor = _actor(payload, session_id)
    auth = getattr(context, "request_auth", None)
    if auth and payload.get("actor"):
        actor = auth.namespace("actor", actor)
    user_auth = auth is not None
    # Uploaded-document text for this session, read from the same scope the upload routes write to.
    run_kwargs: dict[str, Any] = {
        "documents": session_documents.context(document_scope(session_id, auth)),
    }
    if user_auth:
        # auth carries the request's X-Forwarded-Access-Token (read by DurableAgentServer, never
        # persisted). client_for("user") builds a WorkspaceClient from it for the model and tools.
        run_kwargs["workspace_client_for"] = auth.client_for
    # Identity check for the app logs. Logs the mode only, never the token.
    logger.info("agent turn auth: %s", "on-behalf-of-user" if user_auth else "app service principal")
    model = payload.get("model")
    model = model if isinstance(model, str) else None
    outputs = []
    if agent_input is None:
        graph = await agent_module.create_agent_graph(actor, model, **run_kwargs)
        outputs = [
            {"type": "message", "message": message.model_dump()}
            for message in await checkpointed_messages(
                graph, thread_config(session_id, actor), context.invocation_id
            )
        ]
        run_kwargs["graph"] = graph
    # TEMPORARY [timing]: where the time goes between the last streamed delta and the next message.
    turn_start = time.perf_counter()
    last_delta: float | None = None
    first_event = True
    async for event in _serialize_events(
        run_agent(
            agent_input,
            session_id=session_id,
            actor=actor,
            model=model,
            invocation_id=context.invocation_id,
            **run_kwargs,
        )
    ):
        now = time.perf_counter()
        kind = event.get("type")
        if first_event:
            print(f"[timing] turn.first_event type={kind} ms={(now - turn_start) * 1000:.0f}", flush=True)
            first_event = False
        if kind == "delta":
            last_delta = now
        elif last_delta is not None:
            print(
                f"[timing] turn.last_delta_to_{kind} ms={(now - last_delta) * 1000:.0f} "
                f"session={session_id}",
                flush=True,
            )
            last_delta = None
        emit_start = time.perf_counter()
        await context.emit(event)
        emit_ms = (time.perf_counter() - emit_start) * 1000
        if emit_ms > 200:
            print(f"[timing] turn.emit type={kind} ms={emit_ms:.0f}", flush=True)
        if event.get("type") in ("message", "interrupt"):
            outputs.append(event)
    print(f"[timing] turn.total ms={(time.perf_counter() - turn_start) * 1000:.0f}", flush=True)

    interrupted = bool(outputs and outputs[-1].get("type") == "interrupt")
    return {
        "output": [event["message"] if event["type"] == "message" else event for event in outputs],
        "status": "interrupted" if interrupted else "completed",
    }


async def _serialize_events(async_stream: AsyncIterator[Any]) -> AsyncGenerator[dict, None]:
    async for mode, payload in async_stream:
        if mode == "updates":
            if interrupts := payload.get("__interrupt__"):
                for item in interrupts:
                    yield {"type": "interrupt", "id": item.id, "value": item.value}
                continue
            for node_data in payload.values():
                messages = node_data.get("messages", []) if isinstance(node_data, dict) else []
                for message in messages:
                    yield {"type": "message", "message": message.model_dump()}
        elif mode == "messages":
            try:
                chunk = payload[0]
                if isinstance(chunk, AIMessageChunk) and (content := chunk.content):
                    yield {"type": "delta", "content": content, "id": chunk.id}
            except (KeyError, IndexError, TypeError):
                continue
