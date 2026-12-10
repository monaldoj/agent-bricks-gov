"""Reasoning blocks must reach the chat as content lists, not as JSON text.

databricks_langchain JSON-encodes list content from models that return reasoning blocks (e.g. Claude
Opus). ``_RoutedChatDatabricks`` decodes it back so the UI can split reasoning from the answer.
"""

import asyncio
import json

from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

from agent import agent as agent_module
from agent.agent import _RoutedChatDatabricks, _restore_content_blocks
from databricks_langchain import ChatDatabricks

REASONING = {"type": "reasoning", "summary": [{"type": "summary_text", "text": "", "signature": "abc"}]}
TEXT = {"type": "text", "text": "The document reports 12% growth."}
ENCODED = json.dumps([REASONING, TEXT])


def _routed() -> _RoutedChatDatabricks:
    # model_construct skips client setup; the overrides only call the parent and touch message content.
    return _RoutedChatDatabricks.model_construct()


def test_restore_decodes_reasoning_and_text_blocks():
    message = AIMessage(content=ENCODED)
    _restore_content_blocks(message)
    assert message.content == [REASONING, TEXT]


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

    sync_result = _routed()._generate([])
    async_result = asyncio.run(_routed()._agenerate([]))
    assert sync_result.generations[0].message.content == [REASONING, TEXT]
    assert async_result.generations[0].message.content == [REASONING, TEXT]


def test_stream_and_astream_restore_content(monkeypatch):
    def fake_stream(self, messages, stop=None, run_manager=None, **kwargs):
        yield ChatGenerationChunk(message=AIMessageChunk(content=ENCODED))
        yield ChatGenerationChunk(message=AIMessageChunk(content="The answer"))

    async def fake_astream(self, messages, stop=None, run_manager=None, **kwargs):
        for chunk in fake_stream(self, messages):
            yield chunk

    monkeypatch.setattr(ChatDatabricks, "_stream", fake_stream)
    monkeypatch.setattr(ChatDatabricks, "_astream", fake_astream)

    sync_contents = [c.message.content for c in _routed()._stream([])]
    assert sync_contents == [[REASONING, TEXT], "The answer"]

    async def collect():
        return [c.message.content async for c in _routed()._astream([])]

    assert asyncio.run(collect()) == [[REASONING, TEXT], "The answer"]


def test_routed_model_is_the_class_the_agent_uses():
    assert agent_module._RoutedChatDatabricks is _RoutedChatDatabricks
