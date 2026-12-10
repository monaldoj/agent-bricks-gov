"""Genie Agent tools that request visualizations from Genie.

``databricks_agentkit.langgraph.genie_tools`` does not pass ``enable_visualization`` to the Genie
conversation API, so Genie never generates viz attachments through it. This module builds the same three
tools per space (``<id>_ask``, ``<id>_poll``, ``<id>_query_result``) with the same names and outputs, but
its ``ask`` sets ``enable_visualization=True`` on every submitted question. The viz attachments then appear
in the message's ``attachments`` and are processed by ``agent/genie_viz.py`` into the ``genie-viz`` block.

``ask`` is a copy of the packaged implementation with that one flag added. It uses two private helpers from
the installed package; re-check them when upgrading ``databricks-agentkit``.
"""

from __future__ import annotations

import asyncio
import os
import time
from functools import partial
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from langchain_core.tools import BaseTool, tool

from databricks_agentkit.runtime.auth import AuthError
from databricks_agentkit.runtime.genie import (
    GenieAgent,
    _identifier,
    _run_in_thread,
)
from databricks_agentkit.runtime.tool_manifest import load_tools

if TYPE_CHECKING:
    from databricks.sdk import WorkspaceClient

ENABLE_VISUALIZATION = True


class VisualizingGenieAgent(GenieAgent):
    """A Genie Agent whose submitted questions ask Genie to generate visualizations."""

    async def ask(self, question: str, conversation_id: str | None = None) -> dict[str, Any]:
        """Ask the configured Genie Agent a data question, or continue a conversation.

        Waits up to two minutes for an answer. Preserve returned attachments, SQL and deep_link.
        If timed_out is true and IDs are returned, call the matching poll tool; do not resubmit.
        If indeterminate_submission is true, submission may still complete but no message ID was
        received: do not resubmit automatically. NOT_SUBMITTED means setup timed out before sending
        the question. FAILED, CANCELLED and QUERY_RESULT_EXPIRED are
        terminal, not successful answers. Use query_result with a query attachment's attachment_id
        to read its rows. Visualization attachments (viz) are returned in attachments. No workspace
        or space selection is needed.
        """
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must not be empty.")
        if conversation_id is not None:
            _identifier(conversation_id, "conversation_id")
        deadline = time.monotonic() + self.wait_seconds
        try:
            client = await asyncio.wait_for(
                _run_in_thread(self._client), timeout=deadline - time.monotonic()
            )
        except asyncio.TimeoutError:
            return self._submission_timeout(conversation_id, indeterminate=False)
        try:
            if conversation_id is None:
                operation = await asyncio.wait_for(
                    _run_in_thread(
                        partial(
                            client.genie.start_conversation,
                            self.space_id,
                            question,
                            enable_visualization=ENABLE_VISUALIZATION,
                        )
                    ),
                    timeout=deadline - time.monotonic(),
                )
                conversation_id = operation.response.conversation_id
            else:
                operation = await asyncio.wait_for(
                    _run_in_thread(
                        partial(
                            client.genie.create_message,
                            self.space_id,
                            conversation_id,
                            question,
                            enable_visualization=ENABLE_VISUALIZATION,
                        )
                    ),
                    timeout=deadline - time.monotonic(),
                )
        except asyncio.TimeoutError:
            return self._submission_timeout(conversation_id, indeterminate=True)
        return await self._wait(
            client, conversation_id, operation.response.message_id, deadline=deadline
        )


def visualizing_genie_tools(
    *, workspace_client_for: Callable[[str], WorkspaceClient] | None = None
) -> list[BaseTool]:
    """Build ask, poll and query-result tools for each configured Genie Agent, with visualization enabled.

    Same binding and auth rules as ``databricks_agentkit.langgraph.genie_tools``; only ``ask`` differs.
    """
    tools: list[BaseTool] = []
    for record in load_tools(expected_framework="langgraph"):
        if record.kind != "genie_agent":
            continue
        if (
            record.auth == "user"
            and workspace_client_for is None
            and os.getenv("DATABRICKS_APP_NAME")
        ):
            raise AuthError(
                "MCP_USER_AUTHORIZATION_MISSING",
                "This deployed Genie integration requires request-user authorization.",
                integration_id=record.id,
            )
        agent = VisualizingGenieAgent(
            record.space_id or "",
            auth=record.auth or "app",
            workspace_client_for=workspace_client_for,
        )
        tools.extend(
            tool(f"{record.id}_{method.__name__}")(method)
            for method in (agent.ask, agent.poll, agent.query_result)
        )
    return tools
