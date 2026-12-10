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
