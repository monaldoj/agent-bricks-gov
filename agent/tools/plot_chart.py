"""Interactive charts for data the agent already has, rendered the same way as Genie results.

``plot_chart`` does not draw anything. It validates the rows the model passes and reports back. The
chart is drawn by the chat UI from the ``genie-viz`` block that ``agent/genie_viz.py`` appends after the
turn. ``chart_results`` reads the successful calls from that turn, so the rows are sent once, as the
tool arguments, and never echoed back into the model's context.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from typing import Any, Literal

from langchain_core.tools import tool

PLOT_CHART_TOOL = "plot_chart"
MAX_ROWS = 500

ChartType = Literal["auto", "bar", "line", "area", "scatter", "donut", "table"]
CellValue = str | float | int | bool | None

_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_TIMESTAMP = re.compile(r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(:\d{2}(\.\d+)?)?(Z|[+-]\d{2}:?\d{2})?$")


def _as_number(value: Any) -> float | None:
    """The finite number a cell holds, or None. Numeric text such as "1200.5" counts as a number."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        number = float(value)
    elif isinstance(value, str):
        try:
            number = float(value.replace(",", ""))
        except ValueError:
            return None
    else:
        return None
    return number if math.isfinite(number) else None


def _column_type(values: Sequence[CellValue]) -> str:
    """A Genie-style type name for one column, so the chart renderer classifies it as it would a Genie column."""
    present = [value for value in values if value is not None and value != ""]
    if present and all(_as_number(value) is not None for value in present):
        return "DOUBLE"
    if present and all(isinstance(value, str) and _DATE.match(value) for value in present):
        return "DATE"
    if present and all(isinstance(value, str) and _TIMESTAMP.match(value) for value in present):
        return "TIMESTAMP"
    return "STRING"


def normalize_chart(
    title: str,
    columns: list[str],
    rows: list[list[CellValue]],
    chart_type: ChartType = "auto",
    description: str = "",
) -> dict[str, Any]:
    """Validate the chart arguments and return one ``genie-viz`` result entry. Raises ``ValueError``.

    The result has the same shape as a Genie query result, so the chat renderer needs no separate path.
    Numeric columns are stored as numbers and date columns as ISO text.
    """
    if not isinstance(title, str) or not title.strip():
        raise ValueError("title must not be empty.")
    if not columns or any(not isinstance(name, str) or not name.strip() for name in columns):
        raise ValueError("columns must be one or more non-empty column names.")
    if not rows:
        raise ValueError("rows must contain at least one row.")
    if len(rows) > MAX_ROWS:
        raise ValueError(f"rows must contain at most {MAX_ROWS} rows; aggregate the data before plotting.")
    for index, row in enumerate(rows):
        if not isinstance(row, list) or len(row) != len(columns):
            raise ValueError(f"row {index} must have exactly {len(columns)} values, one per column.")

    types = [_column_type([row[i] for row in rows]) for i in range(len(columns))]
    data: list[list[Any]] = []
    for row in rows:
        out: list[Any] = []
        for value, type_name in zip(row, types, strict=True):
            if value is None or value == "":
                out.append(None)
            elif type_name == "DOUBLE":
                out.append(_as_number(value))
            else:
                out.append(str(value))
        data.append(out)

    return {
        "space_id": None,
        "conversation_id": None,
        "message_id": None,
        "status": "COMPLETED",
        "deep_link": None,
        "text": None,
        "queries": [
            {
                "attachment_id": None,
                "title": title.strip(),
                "description": description.strip(),
                "sql": None,
                "statement_id": None,
                "query_result_metadata": None,
                "statement_response": {
                    "status": {"state": "SUCCEEDED"},
                    "manifest": {
                        "schema": {
                            "columns": [
                                {"name": name, "type_name": type_name}
                                for name, type_name in zip(columns, types, strict=True)
                            ]
                        },
                        "total_row_count": len(data),
                        "truncated": False,
                    },
                    "result": {"data_array": data},
                },
                "statement_response_source": "plot_chart",
            }
        ],
        "viz": [],
        "attachments": [],
        "chartImageUrl": None,
        "chart_type": chart_type,
    }


@tool
def plot_chart(
    title: str,
    columns: list[str],
    rows: list[list[str | float | int | bool | None]],
    chart_type: ChartType = "auto",
    description: str = "",
) -> str:
    """Plot data as an interactive chart shown to the user below your reply.

    Use when the user asks for a chart, graph, plot or visualization of data. Pass only values you have
    read from a tool result or the conversation; never invent numbers. Put the category or date column
    first and the numeric columns after it, and aggregate first if there are more than 500 rows.
    chart_type is "auto" unless the user names one of: bar, line, area, scatter, donut, table.
    Do not repeat the rows or write JSON in your reply; describe what the chart shows.
    """
    try:
        normalize_chart(title, columns, rows, chart_type, description)
    except ValueError as error:
        return json.dumps({"status": "error", "error": str(error)})
    return json.dumps({"status": "rendered", "title": title.strip(), "chart_type": chart_type, "rows": len(rows)})
