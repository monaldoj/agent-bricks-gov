"""Reasoning blocks must never be replayed as content, and content must stay a plain string.

databricks_langchain JSON-encodes list content from models that return reasoning blocks (e.g. Claude
Opus). ``_RoutedChatDatabricks`` reduces that to the visible text. Reasoning blocks are dropped because
Anthropic rejects a thinking block with empty thinking text when it is sent back in history.
"""

import asyncio
import json

from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

from agent import agent as agent_module
from agent.agent import _RoutedChatDatabricks, _restore_content_blocks
from databricks_langchain import ChatDatabricks

# Shape Opus returns: an empty-text reasoning block with a signature, then the answer text.
REASONING = {"type": "reasoning", "summary": [{"type": "summary_text", "text": "", "signature": "abc"}]}
TEXT = {"type": "text", "text": "The document reports 12% growth."}
ENCODED = json.dumps([REASONING, TEXT])


def _routed() -> _RoutedChatDatabricks:
    # model_construct skips client setup; the overrides only call the parent and touch message content.
    return _RoutedChatDatabricks.model_construct()


def test_restore_reduces_block_list_to_visible_text():
    message = AIMessage(content=ENCODED)
    _restore_content_blocks(message)
    assert message.content == "The document reports 12% growth."


def test_restore_drops_reasoning_only_content_to_empty_string():
    message = AIMessageChunk(content=json.dumps([REASONING]))
    _restore_content_blocks(message)
    assert message.content == ""


def test_restore_leaves_ordinary_text_and_other_json_alone():
    for text in [
        "Plain answer.",
        "[1, 2, 3]",
        '["just", "strings"]',
        '[{"type": "invoice", "id": 7}]',
        "[partial stream",
        "",
    ]:
        message = AIMessage(content=text)
        _restore_content_blocks(message)
        assert message.content == text


def test_generate_and_agenerate_restore_content(monkeypatch):
    def fake_generate(self, messages, stop=None, run_manager=None, **kwargs):
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=ENCODED))])

    async def fake_agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        return fake_generate(self, messages)

    monkeypatch.setattr(ChatDatabricks, "_generate", fake_generate)
    monkeypatch.setattr(ChatDatabricks, "_agenerate", fake_agenerate)

    expected = "The document reports 12% growth."
    assert _routed()._generate([]).generations[0].message.content == expected
    assert asyncio.run(_routed()._agenerate([])).generations[0].message.content == expected


def test_stream_and_astream_keep_every_chunk_a_string(monkeypatch):
    def fake_stream(self, messages, stop=None, run_manager=None, **kwargs):
        yield ChatGenerationChunk(message=AIMessageChunk(content=json.dumps([REASONING])))
        yield ChatGenerationChunk(message=AIMessageChunk(content=json.dumps([REASONING, TEXT])))
        yield ChatGenerationChunk(message=AIMessageChunk(content=" and more"))

    async def fake_astream(self, messages, stop=None, run_manager=None, **kwargs):
        for chunk in fake_stream(self, messages):
            yield chunk

    monkeypatch.setattr(ChatDatabricks, "_stream", fake_stream)
    monkeypatch.setattr(ChatDatabricks, "_astream", fake_astream)

    expected = ["", "The document reports 12% growth.", " and more"]
    assert [c.message.content for c in _routed()._stream([])] == expected

    async def collect():
        return [c.message.content async for c in _routed()._astream([])]

    assert asyncio.run(collect()) == expected


def test_merged_stream_has_no_list_or_raw_string_mix(monkeypatch):
    # LangGraph merges streamed chunks with `+`. Mixing list and string chunks used to leave raw strings
    # inside a list, which the endpoint rejects. Every chunk is a string now, so the merge is a string.
    def fake_stream(self, messages, stop=None, run_manager=None, **kwargs):
        yield ChatGenerationChunk(message=AIMessageChunk(content=json.dumps([REASONING])))
        yield ChatGenerationChunk(message=AIMessageChunk(content=json.dumps([REASONING])))
        yield ChatGenerationChunk(message=AIMessageChunk(content="Answer"))

    monkeypatch.setattr(ChatDatabricks, "_stream", fake_stream)

    merged = None
    for chunk in _routed()._stream([]):
        merged = chunk.message if merged is None else merged + chunk.message
    assert merged.content == "Answer"


def test_routed_model_is_the_class_the_agent_uses():
    assert agent_module._RoutedChatDatabricks is _RoutedChatDatabricks
