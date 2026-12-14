import json

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent.genie_viz import GenieVizMiddleware, parse_tool_output


def _ask_output():
    return {
        "space_id": "sp1",
        "conversation_id": "c1",
        "message_id": "m1",
        "status": "COMPLETED",
        "attachments": [
            {"attachment_id": "q1", "query": {"title": "Revenue", "query": "select 1"}},
            {"attachment_id": "v1", "viz": {"title": "Revenue chart", "query_attachment_id": "q1"}},
        ],
    }


def _messages():
    return [
        HumanMessage(content="revenue by region?"),
        AIMessage(content="", tool_calls=[{"id": "t1", "name": "sp_ask", "args": {}}]),
        ToolMessage(content=json.dumps(_ask_output()), name="sp_ask", tool_call_id="t1"),
        AIMessage(content="Revenue is concentrated in EMEA."),
    ]


STATEMENT = {
    "status": {"state": "SUCCEEDED"},
    "manifest": {
        "schema": {"columns": [{"name": "region", "type_name": "STRING"}]},
        "total_row_count": 1,
    },
    "result": {"data_array": [["EMEA"]]},
}


def _block(middleware, messages):
    update = middleware.after_agent({"messages": messages})
    return None if update is None else update["messages"][0].content


def test_visualization_turn_gets_rows_without_a_query_result_call():
    calls = []

    def fetch(space_id, conversation_id, message_id, attachment_id):
        calls.append((space_id, conversation_id, message_id, attachment_id))
        return STATEMENT

    block = _block(GenieVizMiddleware(fetch_rows=fetch), _messages())

    assert calls == [("sp1", "c1", "m1", "q1")]
    payload = json.loads(block.split("\n", 1)[1].rsplit("\n", 1)[0])
    query = payload["results"][0]["queries"][0]
    assert query["statement_response_source"] == "raw"
    assert query["statement_response"]["result"]["data_array"] == [["EMEA"]]
    assert payload["results"][0]["viz"][0]["attachment_id"] == "v1"


def test_failed_row_fetch_still_renders_the_visualization():
    def fetch(*_):
        raise PermissionError("no access to the query result")

    block = _block(GenieVizMiddleware(fetch_rows=fetch), _messages())

    payload = json.loads(block.split("\n", 1)[1].rsplit("\n", 1)[0])
    query = payload["results"][0]["queries"][0]
    assert query["statement_response"] is None
    assert payload["results"][0]["viz"][0]["attachment_id"] == "v1"


def test_without_a_fetcher_the_middleware_keeps_its_previous_behaviour():
    block = _block(GenieVizMiddleware(), _messages())
    payload = json.loads(block.split("\n", 1)[1].rsplit("\n", 1)[0])
    assert payload["results"][0]["queries"][0]["statement_response"] is None


def test_parse_tool_output_accepts_json_text():
    assert parse_tool_output('{"a": 1}') == {"a": 1}


# Shapes verified against a live managed Genie Agent MCP server (/api/2.0/mcp/genie/<space_id>).
SPACE = "01f17634f62c1b3abc504f911f82c691"
MANAGED_ASK = {
    "content": {
        "queryAttachments": [
            {
                "query": "SELECT issue_category, COUNT(*) AS n FROM t GROUP BY 1",
                "description": "Interactions by issue category.",
                "statement_response": {
                    "statement_id": "s1",
                    **STATEMENT,
                    "result": {"data_array": [{"values": [{"string_value": "EMEA"}]}]},
                },
            }
        ],
        "textAttachments": ["Billing leads."],
    },
    "conversationId": "c1",
    "messageId": "m1",
    "status": "COMPLETED",
}
FULL_MESSAGE = {
    "attachments": [
        {"attachment_id": "q1", "query": {"query": "SELECT ...", "statement_id": "s1"}},
        {"attachment_id": "v1", "viz": {"query_attachment_id": "q1"}},
    ]
}


def _managed_messages():
    name = f"query_space_{SPACE}"
    return [
        HumanMessage(content="bar chart of interactions by issue category"),
        AIMessage(content="", tool_calls=[{"id": "t1", "name": name, "args": {}}]),
        ToolMessage(content=[{"type": "text", "text": json.dumps(MANAGED_ASK)}], name=name, tool_call_id="t1"),
        AIMessage(content="Billing leads."),
    ]


def _payload(block):
    return json.loads(block.split("\n", 1)[1].rsplit("\n", 1)[0])


def test_managed_genie_mcp_answer_gets_its_visualization_and_inline_rows():
    message_calls, row_calls = [], []

    def fetch_message(*ids):
        message_calls.append(ids)
        return FULL_MESSAGE

    def fetch_rows(*ids):
        row_calls.append(ids)
        return STATEMENT

    block = _block(
        GenieVizMiddleware(fetch_rows=fetch_rows, fetch_message=fetch_message), _managed_messages()
    )

    assert message_calls == [(SPACE, "c1", "m1")]
    assert row_calls == []  # the MCP returned the rows inline
    result = _payload(block)["results"][0]
    assert (result["space_id"], result["conversation_id"], result["message_id"]) == (SPACE, "c1", "m1")
    assert result["viz"] == [{"attachment_id": "v1", "title": None, "query_attachment_id": "q1"}]
    assert result["queries"][0]["statement_response"]["result"]["data_array"] == [["EMEA"]]
    assert result["text"] == "Billing leads."


def test_managed_genie_mcp_answer_without_message_read_still_shows_rows():
    def fetch_message(*_):
        raise PermissionError("denied")

    result = _payload(_block(GenieVizMiddleware(fetch_message=fetch_message), _managed_messages()))["results"][0]

    assert result["viz"] == []
    assert result["queries"][0]["statement_response"]["result"]["data_array"] == [["EMEA"]]
