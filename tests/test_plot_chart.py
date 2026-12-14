import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent.genie_viz import GenieVizMiddleware
from agent.tools.plot_chart import MAX_ROWS, normalize_chart, plot_chart


def _payload(block):
    return json.loads(block.split("\n", 1)[1].rsplit("\n", 1)[0])


def _plot_turn(args, call_id="p1", reply="Here is the chart."):
    """A turn with no Genie calls in which the agent called plot_chart with ``args``."""
    return [
        HumanMessage(content="chart this"),
        AIMessage(content="", tool_calls=[{"id": call_id, "name": "plot_chart", "args": args}]),
        ToolMessage(content=plot_chart.invoke(args), name="plot_chart", tool_call_id=call_id),
        AIMessage(content=reply),
    ]


SALES = {
    "title": "Sales by region",
    "columns": ["Region", "Revenue"],
    "rows": [["EMEA", 1200.5], ["APAC", "980"], ["AMER", None]],
    "chart_type": "bar",
}


def test_normalize_infers_genie_style_column_types():
    chart = normalize_chart(
        "Trend",
        ["Day", "Stamp", "Label", "Amount"],
        [
            ["2026-01-01", "2026-01-01T09:30:00Z", "a", "1,200"],
            ["2026-01-02", "2026-01-02 10:00", "b", 3],
        ],
    )

    columns = chart["queries"][0]["statement_response"]["manifest"]["schema"]["columns"]
    assert [c["type_name"] for c in columns] == ["DATE", "TIMESTAMP", "STRING", "DOUBLE"]
    data = chart["queries"][0]["statement_response"]["result"]["data_array"]
    assert data[0] == ["2026-01-01", "2026-01-01T09:30:00Z", "a", 1200.0]
    assert data[1][3] == 3.0


def test_normalize_keeps_numeric_text_as_numbers_and_blanks_as_null():
    chart = normalize_chart("Sales", ["Region", "Revenue"], [["EMEA", "980"], ["APAC", None]])

    data = chart["queries"][0]["statement_response"]["result"]["data_array"]
    assert data == [["EMEA", 980.0], ["APAC", None]]


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"title": " ", "columns": ["a"], "rows": [[1]]}, "title"),
        ({"title": "t", "columns": [], "rows": [[1]]}, "columns"),
        ({"title": "t", "columns": ["a"], "rows": []}, "at least one row"),
        ({"title": "t", "columns": ["a", "b"], "rows": [[1]]}, "exactly 2 values"),
        ({"title": "t", "columns": ["a"], "rows": [[i] for i in range(MAX_ROWS + 1)]}, "at most"),
    ],
)
def test_normalize_rejects_bad_input(kwargs, message):
    with pytest.raises(ValueError, match=message):
        normalize_chart(**kwargs)


def test_tool_reports_rendered_for_valid_input_and_error_otherwise():
    rendered = json.loads(plot_chart.invoke(SALES))
    assert rendered == {"status": "rendered", "title": "Sales by region", "chart_type": "bar", "rows": 3}

    failed = json.loads(plot_chart.invoke({"title": "t", "columns": ["a"], "rows": []}))
    assert failed["status"] == "error"
    assert "at least one row" in failed["error"]


def test_plot_chart_renders_a_chart_without_any_genie_call():
    block = GenieVizMiddleware().after_agent({"messages": _plot_turn(SALES)})["messages"][0].content

    payload = _payload(block)
    assert payload["schema_version"] == 1
    [result] = payload["results"]
    assert result["chart_type"] == "bar"
    assert result["viz"] == []
    query = result["queries"][0]
    assert query["title"] == "Sales by region"
    assert query["sql"] is None
    assert query["statement_response"]["result"]["data_array"][0] == ["EMEA", 1200.5]


def test_rejected_plot_chart_call_adds_no_chart():
    messages = _plot_turn({"title": "t", "columns": ["a"], "rows": []})

    assert GenieVizMiddleware().after_agent({"messages": messages}) is None


def test_chart_and_genie_results_share_one_block():
    genie_ask = {
        "space_id": "sp1",
        "conversation_id": "c1",
        "message_id": "m1",
        "status": "COMPLETED",
        "attachments": [{"attachment_id": "q1", "query": {"title": "Revenue", "query": "select 1"}}],
    }
    messages = [
        HumanMessage(content="revenue, and chart the regions"),
        AIMessage(content="", tool_calls=[{"id": "t1", "name": "sp_ask", "args": {}}]),
        ToolMessage(content=json.dumps(genie_ask), name="sp_ask", tool_call_id="t1"),
        *_plot_turn(SALES, call_id="p1")[1:3],
        AIMessage(content="Done."),
    ]

    block = GenieVizMiddleware().after_agent({"messages": messages})["messages"][0].content

    results = _payload(block)["results"]
    assert [r["queries"][0]["title"] for r in results] == ["Revenue", "Sales by region"]


def test_plot_chart_is_dropped_when_genie_already_made_the_visualization():
    genie_ask = {
        "space_id": "sp1",
        "conversation_id": "c1",
        "message_id": "m1",
        "status": "COMPLETED",
        "attachments": [
            {"attachment_id": "q1", "query": {"title": "Revenue", "query": "select 1"}},
            {"attachment_id": "v1", "viz": {"query_attachment_id": "q1"}},
        ],
    }
    messages = [
        HumanMessage(content="chart revenue by region"),
        AIMessage(content="", tool_calls=[{"id": "t1", "name": "sp_ask", "args": {}}]),
        ToolMessage(content=json.dumps(genie_ask), name="sp_ask", tool_call_id="t1"),
        *_plot_turn(SALES, call_id="p1")[1:3],
        AIMessage(content="Done."),
    ]

    block = GenieVizMiddleware().after_agent({"messages": messages})["messages"][0].content

    results = _payload(block)["results"]
    assert len(results) == 1
    assert results[0]["viz"][0]["attachment_id"] == "v1"


def test_earlier_turn_charts_are_not_repeated():
    old = _plot_turn(SALES, call_id="old")
    messages = old + [HumanMessage(content="thanks"), AIMessage(content="You're welcome.")]

    assert GenieVizMiddleware().after_agent({"messages": messages}) is None
