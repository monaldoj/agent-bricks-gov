"""Structured Genie results for the frontend: a LangGraph tool-output processor and a fenced-block renderer.

``databricks_agentkit.langgraph.genie_tools`` gives each configured Genie space three tools:
``<id>_ask``, ``<id>_poll`` and ``<id>_query_result``. Their outputs (verified against the installed
package, see README.md) carry the space, conversation and message IDs, generated SQL attachments,
viz attachments and, for query results, rows. ``GenieVizMiddleware`` collects those outputs from the
current turn and appends one fenced block to the reply::

    ```genie-viz
    {"schema_version": 1, "results": [...]}
    ```

The block is built deterministically from the tool outputs. The model never copies SQL or rows, so
it cannot drift from what Genie returned. The contract is documented in README.md.

Tool names that differ from the installed package (managed Genie MCP names such as ``genie_ask``,
``genie_poll_response`` and ``genie_get_query_result``) are also recognized, but those shapes are
unverified here.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from agent.tools.plot_chart import PLOT_CHART_TOOL, normalize_chart

FENCE_INFO = "genie-viz"
SCHEMA_VERSION = 1

logger = logging.getLogger(__name__)

# (space_id, conversation_id, message_id, attachment_id) -> the statement response for a query attachment.
RowFetcher = Callable[[str, str, str, str], dict[str, Any]]
# (space_id, conversation_id, message_id) -> the full Genie message (``GenieMessage.as_dict()``).
MessageFetcher = Callable[[str, str, str], dict[str, Any]]

# Managed Genie Agent MCP (/api/2.0/mcp/genie/<space_id>) tool names: the space ID is the suffix.
# Verified against a live server: outputs are ``{"content": {"queryAttachments": [...], "textAttachments":
# [...]}, "conversationId", "messageId", "status"}``, without attachment IDs or viz attachments, so the
# full message is read with the Genie API to find the visualization.
_MANAGED_ASK_PREFIX = "query_space_"
_MANAGED_POLL_PREFIX = "poll_response_"

# Suffixes of the native tool names (verified) and of the managed-MCP names (unverified).
_ASK_SUFFIXES = ("_ask",)
_POLL_SUFFIXES = ("_poll", "_poll_response")
_RESULT_SUFFIXES = ("_query_result", "_get_query_result")
# Field name for chart image URLs. Not present in the installed SDK's Genie types, so unverified.
_CHART_URL_KEYS = ("chartImageUrl", "chart_image_url")


def classify_tool(name: str | None) -> str | None:
    """``"ask"``, ``"poll"`` or ``"query_result"`` for a Genie tool name, else None."""
    if not name:
        return None
    if name.endswith(_RESULT_SUFFIXES):
        return "query_result"
    if name.endswith(_POLL_SUFFIXES):
        return "poll"
    if name.endswith(_ASK_SUFFIXES):
        return "ask"
    return None


def parse_tool_output(content: Any) -> dict[str, Any] | None:
    """The dict a Genie tool returned, from a ToolMessage's content (JSON text, content blocks or dict)."""
    if isinstance(content, dict):
        return content
    if isinstance(content, list):
        content = "".join(
            block.get("text", "") if isinstance(block, dict) else str(block) for block in content
        )
    if not isinstance(content, str):
        return None
    try:
        value = json.loads(content)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def current_turn_messages(messages: Sequence[BaseMessage]) -> Sequence[BaseMessage]:
    """Messages after the latest user message: the tool calls made while answering this turn."""
    for index in range(len(messages) - 1, -1, -1):
        if isinstance(messages[index], HumanMessage):
            return messages[index + 1 :]
    return messages


@dataclass
class _Turn:
    """One Genie message (a question and its answer), accumulated from ask/poll outputs."""

    space_id: str | None = None
    conversation_id: str | None = None
    message_id: str | None = None
    status: str | None = None
    deep_link: str | None = None
    text: str | None = None
    attachments: list[dict[str, Any]] = field(default_factory=list)
    chart_image_url: str | None = None


def _find_chart_url(value: Any) -> str | None:
    if isinstance(value, dict):
        for key in _CHART_URL_KEYS:
            if isinstance(value.get(key), str) and value[key]:
                return value[key]
        for nested in value.values():
            found = _find_chart_url(nested)
            if found:
                return found
    elif isinstance(value, list):
        for nested in value:
            found = _find_chart_url(nested)
            if found:
                return found
    return None


def _text_content(attachments: Iterable[dict[str, Any]]) -> str | None:
    texts = [
        str(att["text"]["content"])
        for att in attachments
        if isinstance(att.get("text"), dict) and att["text"].get("content")
    ]
    return "\n\n".join(texts) or None


def _statement_response(output: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """The SQL statement response for one query result, and where it came from.

    A managed Genie MCP result includes ``statement_response`` directly and is passed through raw.
    The installed native ``query_result`` tool returns ``columns`` and ``rows`` instead, so the same
    shape is rebuilt from them and labeled as reconstructed.
    """
    raw = output.get("statement_response")
    if isinstance(raw, dict):
        return raw, "raw"
    status = output.get("status")
    state = status.get("state") if isinstance(status, dict) else status
    total = output.get("total_row_count")
    return (
        {
            "status": {"state": state} if state is not None else None,
            "manifest": {
                "schema": {"columns": output.get("columns") or []},
                "total_row_count": total,
                "truncated": bool(output.get("truncated")),
            },
            "result": {"data_array": output.get("rows") or []},
        },
        "reconstructed_from_query_result_rows",
    )


def build_payload(tool_outputs: Iterable[tuple[str | None, dict[str, Any]]]) -> dict[str, Any] | None:
    """The genie-viz payload for the Genie tool outputs of one turn, or None if there is nothing to show.

    ``tool_outputs`` is ``(tool_name, output)`` pairs in call order. A result is included only when
    Genie returned a query attachment, a query result or chart metadata. Text-only answers, such as a
    clarifying question, produce no payload.
    """
    turns: dict[tuple[str | None, str | None, str | None], _Turn] = {}
    results_by_attachment: dict[str, dict[str, Any]] = {}
    last_key: tuple[str | None, str | None, str | None] | None = None

    for tool_name, output in tool_outputs:
        kind = classify_tool(tool_name)
        if kind is None:
            continue
        if kind in ("ask", "poll"):
            key = (
                output.get("space_id"),
                output.get("conversation_id"),
                output.get("message_id"),
            )
            if key[1] is None and key[2] is None:
                continue
            turn = turns.setdefault(key, _Turn(*key))
            turn.status = output.get("status") or turn.status
            turn.deep_link = output.get("deep_link") or turn.deep_link
            if isinstance(output.get("attachments"), list):
                turn.attachments = [a for a in output["attachments"] if isinstance(a, dict)]
            turn.text = _text_content(turn.attachments) or turn.text
            turn.chart_image_url = _find_chart_url(output) or turn.chart_image_url
            last_key = key
        elif kind == "query_result":
            attachment_id = output.get("attachment_id")
            if isinstance(attachment_id, str):
                results_by_attachment[attachment_id] = output
            chart = _find_chart_url(output)
            if chart and last_key is not None:
                turns[last_key].chart_image_url = chart

    results: list[dict[str, Any]] = []
    for turn in turns.values():
        queries: list[dict[str, Any]] = []
        viz: list[dict[str, Any]] = []
        for attachment in turn.attachments:
            query = attachment.get("query")
            if isinstance(query, dict):
                attachment_id = attachment.get("attachment_id")
                entry: dict[str, Any] = {
                    "attachment_id": attachment_id,
                    "title": query.get("title"),
                    "description": query.get("description"),
                    "sql": query.get("query"),
                    "statement_id": query.get("statement_id"),
                    "query_result_metadata": query.get("query_result_metadata"),
                    "statement_response": None,
                    "statement_response_source": None,
                }
                if attachment_id in results_by_attachment:
                    entry["statement_response"], entry["statement_response_source"] = (
                        _statement_response(results_by_attachment[attachment_id])
                    )
                queries.append(entry)
            if isinstance(attachment.get("viz"), dict):
                viz.append(
                    {
                        "attachment_id": attachment.get("attachment_id"),
                        "title": attachment["viz"].get("title"),
                        "query_attachment_id": attachment["viz"].get("query_attachment_id"),
                    }
                )
        if not (queries or viz or turn.chart_image_url):
            continue
        results.append(
            {
                "space_id": turn.space_id,
                "conversation_id": turn.conversation_id,
                "message_id": turn.message_id,
                "status": turn.status,
                "deep_link": turn.deep_link,
                "text": turn.text,
                "queries": queries,
                "viz": viz,
                "attachments": turn.attachments,
                # Unverified: no chart image URL field exists in the installed SDK's Genie types.
                "chartImageUrl": turn.chart_image_url,
            }
        )
    if not results:
        return None
    return {"schema_version": SCHEMA_VERSION, "results": results}


def render_fence(payload: dict[str, Any]) -> str:
    """The payload as a fenced ``genie-viz`` block. Backticks are escaped so the fence cannot close early."""
    body = json.dumps(payload, ensure_ascii=False, indent=2, default=str)
    # Backticks can only occur inside JSON strings, where ` is an equivalent escape.
    body = body.replace("`", "\\u0060")
    return f"```{FENCE_INFO}\n{body}\n```"


def genie_viz_block(messages: Sequence[BaseMessage]) -> str | None:
    """The fenced block for the Genie tool calls in the current turn of ``messages``, or None."""
    outputs: list[tuple[str | None, dict[str, Any]]] = []
    for message in current_turn_messages(messages):
        if not isinstance(message, ToolMessage):
            continue
        output = parse_tool_output(message.content)
        if output is not None:
            outputs.append((message.name, output))
    payload = build_payload(outputs)
    return render_fence(payload) if payload is not None else None


def _turn_outputs(messages: Sequence[BaseMessage]) -> list[tuple[str | None, dict[str, Any]]]:
    """``(tool_name, output)`` for each parseable Genie tool result in the current turn."""
    outputs: list[tuple[str | None, dict[str, Any]]] = []
    for message in current_turn_messages(messages):
        if not isinstance(message, ToolMessage):
            continue
        output = parse_tool_output(message.content)
        if output is not None:
            outputs.append((message.name, output))
    return outputs


def _managed_space(name: str | None) -> tuple[str, str] | None:
    """``("ask" | "poll", space_id)`` for a managed Genie Agent MCP tool name, else None."""
    for prefix, kind in ((_MANAGED_ASK_PREFIX, "ask"), (_MANAGED_POLL_PREFIX, "poll")):
        if name and name.startswith(prefix) and len(name) > len(prefix):
            return kind, name[len(prefix) :]
    return None


def _plain_rows(statement: Any) -> Any:
    """``statement`` with protobuf-JSON rows (``{"values": [{"string_value": ...}]}``, as the managed MCP
    returns them) rewritten to the plain ``[[...]]`` arrays the Statement Execution API and the UI use."""
    if not isinstance(statement, dict):
        return statement
    result = statement.get("result")
    rows = result.get("data_array") if isinstance(result, dict) else None
    if not isinstance(rows, list) or not any(isinstance(r, dict) for r in rows):
        return statement

    def scalar(cell: Any) -> Any:
        if not isinstance(cell, dict):
            return cell
        return next((v for k, v in cell.items() if k != "null_value"), None)

    plain = [
        [scalar(cell) for cell in row.get("values") or []] if isinstance(row, dict) else row
        for row in rows
    ]
    return {**statement, "result": {**result, "data_array": plain}}


def _managed_outputs(
    outputs: Sequence[tuple[str | None, dict[str, Any]]], fetch_message: MessageFetcher | None
) -> list[tuple[str | None, dict[str, Any]]]:
    """Native-shaped ``(tool_name, output)`` pairs for the managed Genie Agent MCP calls in ``outputs``.

    Each completed message is read once with ``fetch_message`` for its attachments (with IDs, including
    viz). Rows the MCP returned inline are passed on as query results so they are not fetched again.
    Without a fetcher, or if the read fails, the inline queries are still shown, without the PNG.
    """
    converted: list[tuple[str | None, dict[str, Any]]] = []
    seen: set[tuple[str, str, str]] = set()
    for name, output in outputs:
        managed = _managed_space(name)
        if managed is None:
            continue
        kind, space_id = managed
        conversation_id, message_id = output.get("conversationId"), output.get("messageId")
        if not (conversation_id and message_id) or output.get("status") != "COMPLETED":
            continue
        key = (space_id, conversation_id, message_id)
        if key in seen:
            continue
        seen.add(key)
        content = output.get("content") if isinstance(output.get("content"), dict) else {}
        inline = [q for q in content.get("queryAttachments") or [] if isinstance(q, dict)]

        attachments: list[dict[str, Any]] | None = None
        if fetch_message is not None:
            try:
                attachments = fetch_message(space_id, conversation_id, message_id).get("attachments") or []
            except Exception:  # noqa: BLE001 - the reply still renders from the inline queries
                logger.warning("Could not read Genie message %s", message_id, exc_info=True)
        if attachments is None:
            # No attachment IDs to work with: number the inline queries so their rows still attach.
            attachments = [
                {"attachment_id": f"mcp-{message_id}-{i}", "query": {"query": q.get("query"),
                 "description": q.get("description")}}
                for i, q in enumerate(inline)
            ]
            rows = {a["attachment_id"]: q.get("statement_response") for a, q in zip(attachments, inline)}
        else:
            by_statement = {
                (q.get("statement_response") or {}).get("statement_id"): q.get("statement_response")
                for q in inline
            }
            rows = {
                a.get("attachment_id"): by_statement.get(a["query"].get("statement_id"))
                for a in attachments
                if isinstance(a, dict) and isinstance(a.get("query"), dict)
            }
        texts = [t for t in content.get("textAttachments") or [] if isinstance(t, str)]
        if texts and not any(isinstance(a, dict) and a.get("text") for a in attachments):
            attachments = [*attachments, {"text": {"content": "\n\n".join(texts)}}]

        converted.append(
            (
                f"{space_id}_{kind}",
                {
                    "space_id": space_id,
                    "conversation_id": conversation_id,
                    "message_id": message_id,
                    "status": output.get("status"),
                    "attachments": attachments,
                },
            )
        )
        converted.extend(
            (
                "genie_mcp_query_result",
                {"attachment_id": attachment_id, "statement_response": _plain_rows(statement)},
            )
            for attachment_id, statement in rows.items()
            if attachment_id and isinstance(statement, dict)
        )
    return converted


def _missing_query_results(
    outputs: Sequence[tuple[str | None, dict[str, Any]]], fetch: RowFetcher
) -> list[tuple[str | None, dict[str, Any]]]:
    """Rows for query attachments the model never read with its query-result tool.

    Genie's visualization arrives without rows, and the model only reads rows when it calls the query-result
    tool. So every query attachment in the turn that lacks a result is fetched here, which makes the
    interactive chart available for each visualization. A failed fetch leaves that attachment without rows.
    """
    have = {
        output.get("attachment_id")
        for name, output in outputs
        if classify_tool(name) == "query_result"
    }
    fetched: list[tuple[str | None, dict[str, Any]]] = []
    for name, output in outputs:
        if classify_tool(name) not in ("ask", "poll"):
            continue
        for attachment in output.get("attachments") or []:
            if not isinstance(attachment, dict) or not isinstance(attachment.get("query"), dict):
                continue
            attachment_id = attachment.get("attachment_id")
            if not attachment_id or attachment_id in have:
                continue
            try:
                statement = fetch(
                    output.get("space_id"),
                    output.get("conversation_id"),
                    output.get("message_id"),
                    attachment_id,
                )
            except Exception:  # noqa: BLE001 - rows are optional; the reply still renders without them
                logger.warning("Could not read Genie query rows for attachment %s", attachment_id, exc_info=True)
                continue
            have.add(attachment_id)
            fetched.append(
                ("genie_fetched_query_result", {"attachment_id": attachment_id, "statement_response": statement})
            )
    return fetched


def chart_results(messages: Sequence[BaseMessage]) -> list[dict[str, Any]]:
    """``genie-viz`` result entries for the ``plot_chart`` calls in the current turn that rendered.

    A call counts only when its ToolMessage reports ``status: rendered``. The rows come from the call's
    arguments, so the chart is exactly what the model sent. Calls the tool rejected are skipped.
    """
    turn = current_turn_messages(messages)
    rendered = {
        message.tool_call_id
        for message in turn
        if isinstance(message, ToolMessage)
        and (output := parse_tool_output(message.content)) is not None
        and output.get("status") == "rendered"
    }
    results: list[dict[str, Any]] = []
    for message in turn:
        if not isinstance(message, AIMessage):
            continue
        for call in message.tool_calls:
            if call.get("name") != PLOT_CHART_TOOL or call.get("id") not in rendered:
                continue
            try:
                results.append(normalize_chart(**call.get("args", {})))
            except (TypeError, ValueError):
                logger.warning("Skipping a plot_chart call whose arguments no longer validate", exc_info=True)
    return results


class GenieVizMiddleware(AgentMiddleware):
    """Tool-output processor: after the agent finishes a turn, append a genie-viz block if there are results.

    Results come from two sources in the same block: Genie tool outputs, and ``plot_chart`` calls made
    by the agent for data it chose to chart. The block is added as its own assistant message after the
    model's explanation. The explanation is not modified, and no state is held between turns.
    ``fetch_rows`` reads query rows the model did not read, and ``fetch_message`` reads the full message
    behind a managed Genie Agent MCP answer (for its viz attachment), both through the same Genie identity
    as the turn's tools.
    """

    def __init__(
        self, fetch_rows: RowFetcher | None = None, fetch_message: MessageFetcher | None = None
    ) -> None:
        super().__init__()
        self._fetch_rows = fetch_rows
        self._fetch_message = fetch_message

    def after_agent(self, state: Any, runtime: Any = None) -> dict[str, Any] | None:
        messages = state["messages"]
        outputs = _turn_outputs(messages)
        outputs = outputs + _managed_outputs(outputs, self._fetch_message)
        if self._fetch_rows is not None:
            outputs = outputs + _missing_query_results(outputs, self._fetch_rows)
        payload = build_payload(outputs)
        genie_results = payload["results"] if payload else []
        # A Genie visualization already gives the user the PNG and the interactive chart, so a plot_chart
        # call in the same turn would only repeat it as a second, interactive-only card.
        if any(result.get("viz") for result in genie_results):
            results = genie_results
        else:
            results = genie_results + chart_results(messages)
        if not results:
            return None
        block = render_fence({"schema_version": SCHEMA_VERSION, "results": results})
        return {"messages": [AIMessage(content=block)]}
