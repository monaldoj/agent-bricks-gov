"""Reasoning blocks must never be printed as chat text.

The chat helpers in ``ui/app.js`` are exercised under Node with a reasoning-only message, which
is what a tool-calling turn produces. Nothing from the structured payload may reach the transcript.
"""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

APP_JS = Path(__file__).resolve().parents[1] / "ui" / "app.js"

_HARNESS = r"""
const fs = require("fs");
const src = fs.readFileSync(process.argv[2], "utf8");
const pick = (name) => {
  const start = src.indexOf(`function ${name}(`);
  if (start < 0) throw new Error(`missing ${name}`);
  let depth = 0;
  let i = src.indexOf("{", start);
  for (; i < src.length; i++) {
    if (src[i] === "{") depth++;
    else if (src[i] === "}" && --depth === 0) break;
  }
  return src.slice(start, i + 1);
};
const names = ["formatJson", "extractText", "extractReasoning", "toolSummary", "normalizeRole"];
const fns = eval("(() => {" + names.map(pick).join("\n") + "; return {" + names.join(",") + "}; })()");
const reasoning = [{ type: "reasoning", summary: [{ type: "summary_text", text: "", signature: "EuwD..." }] }];
const out = {
  system_reasoning_only: fns.toolSummary({ role: "system", content: reasoning }),
  assistant_reasoning_only: fns.toolSummary({ role: "assistant", content: reasoning }),
  extract_reasoning_array: fns.extractText(reasoning),
  extract_typeless_object: fns.extractText({ foo: reasoning }),
  extract_text_part: fns.extractText([{ type: "text", text: "hello" }, reasoning[0]]),
};
process.stdout.write(JSON.stringify(out));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="node is required to run ui/app.js helpers")
def test_reasoning_only_messages_render_no_text(tmp_path):
    harness = tmp_path / "harness.js"
    harness.write_text(_HARNESS)
    result = subprocess.run(
        ["node", str(harness), str(APP_JS)],
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(result.stdout)

    assert out["system_reasoning_only"] == ""
    assert out["assistant_reasoning_only"] == ""
    assert out["extract_reasoning_array"] == ""
    assert out["extract_typeless_object"] == ""
    # Visible text still comes through; the reasoning part beside it does not.
    assert out["extract_text_part"] == "hello"
    assert "summary_text" not in result.stdout
    assert "EuwD" not in result.stdout
