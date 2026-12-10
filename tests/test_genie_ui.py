"""Chat history search and the Genie visualization PNG proxy used by the `ui/` chat app."""

import pytest

from runtime import ui
from tests.test_demo_ui import _client, _FakeStateClient


class _TranscriptClient(_FakeStateClient):
    """Each session has one question and one answer; the answer text differs per session."""

    def list_session_items(self, session_id):
        answers = {"s1": "Revenue grew 12% in the EMEA region.", "s2": "Lead times slipped to 9 weeks."}
        return {
            "session_items": [
                {"item_id": "1", "data": {"role": "user", "content": f"Question about {session_id}"}},
                {"item_id": "2", "data": {"role": "assistant", "content": answers.get(session_id, "")}},
                {"item_id": "3", "data": {"event_type": "checkpoint"}},
            ]
        }


@pytest.fixture(autouse=True)
def _fresh_digest_cache():
    ui._DIGEST_CACHE.clear()
    yield
    ui._DIGEST_CACHE.clear()


def _configured(monkeypatch):
    client = _client(monkeypatch, configured=True)
    monkeypatch.setattr(ui, "_state_client", lambda: _TranscriptClient())
    return client


def test_session_search_returns_titles_for_every_chat(monkeypatch):
    client = _configured(monkeypatch)

    body = client.get("/api/demo/sessions/search").json()

    assert body["managed"] is True
    assert body["query"] == ""
    by_id = {session["session_id"]: session for session in body["sessions"]}
    assert set(by_id) == {"s1", "s2"}  # the public mirror session is not a chat
    assert by_id["s1"]["title"] == "Question about s1"
    assert by_id["s1"]["snippet"] == ""


def test_session_search_matches_transcript_text_with_a_snippet(monkeypatch):
    client = _configured(monkeypatch)

    body = client.get("/api/demo/sessions/search", params={"q": "lead TIMES"}).json()

    assert [session["session_id"] for session in body["sessions"]] == ["s2"]
    assert "Lead times slipped" in body["sessions"][0]["snippet"]


def test_session_search_with_no_match_is_empty(monkeypatch):
    client = _configured(monkeypatch)

    body = client.get("/api/demo/sessions/search", params={"q": "nothing like this"}).json()

    assert body["sessions"] == []


def test_session_search_without_a_session_store_lists_only_the_current_chat(monkeypatch):
    client = _client(monkeypatch)

    body = client.get("/api/demo/sessions/search").json()

    assert body == {
        "sessions": [],
        "current_session_id": "routing-session",
        "managed": False,
        "query": "",
    }


def test_session_digest_is_cached_per_activity_time(monkeypatch):
    calls = []

    class _CountingClient(_TranscriptClient):
        def list_session_items(self, session_id):
            calls.append(session_id)
            return super().list_session_items(session_id)

    first = ui._session_digest(_CountingClient(), "s1", "2026-08-28T12:00:00Z")
    second = ui._session_digest(_CountingClient(), "s1", "2026-08-28T12:00:00Z")
    ui._session_digest(_CountingClient(), "s1", "2026-08-28T13:00:00Z")

    assert first == second
    assert calls == ["s1", "s1"]  # the unchanged session was served from the cache


def test_visualization_png_is_proxied_with_its_genie_resource_name(monkeypatch):
    client = _client(monkeypatch)
    names = []

    def fake_download(_workspace, name):
        names.append(name)
        return b"\x89PNG\r\n\x1a\nfake"

    monkeypatch.setattr(ui, "_download_visualization", fake_download)
    monkeypatch.setattr(ui, "workspace_client", lambda: object())

    response = client.get(
        "/api/demo/genie/visualization",
        params={
            "space_id": "space1",
            "conversation_id": "conv1",
            "message_id": "msg1",
            "attachment_id": "att1",
        },
    )

    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    assert response.content.startswith(b"\x89PNG")
    assert names == ["spaces/space1/conversations/conv1/messages/msg1/attachments/att1"]


@pytest.mark.parametrize("bad", ["a/b", "..", "a%2Fb", "x y"])
def test_visualization_rejects_ids_that_could_change_the_resource_path(monkeypatch, bad):
    client = _client(monkeypatch)
    monkeypatch.setattr(
        ui, "_download_visualization", lambda *_: pytest.fail("must not reach Genie")
    )

    response = client.get(
        "/api/demo/genie/visualization",
        params={
            "space_id": bad,
            "conversation_id": "conv1",
            "message_id": "msg1",
            "attachment_id": "att1",
        },
    )

    assert response.status_code == 422


def test_session_digest_decodes_checkpoint_writes_for_title_and_preview():
    from langchain_core.messages import AIMessage
    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

    serde = JsonPlusSerializer()

    def encoded(value):
        type_name, data = serde.dumps_typed(value)
        return {"type": type_name, "data": __import__("base64").b64encode(data).decode()}

    class _EncodedClient:
        def list_session_items(self, session_id):
            return {
                "session_items": [
                    {
                        "item_id": "w1",
                        "data": {
                            "event_type": "writes",
                            "writes": [
                                {
                                    "channel": "messages",
                                    "value": encoded([{"role": "user", "content": "Where is revenue up?"}]),
                                }
                            ],
                        },
                    },
                    {
                        "item_id": "w2",
                        "data": {
                            "event_type": "writes",
                            "writes": [
                                {
                                    "channel": "messages",
                                    "value": encoded([AIMessage(content="EMEA grew 12% in Q3.")]),
                                }
                            ],
                        },
                    },
                ]
            }

    ui._DIGEST_CACHE.clear()
    digest = ui._session_digest(_EncodedClient(), "enc-1", "2026-08-28T12:00:00Z")
    assert digest["title"] == "Where is revenue up?"
    assert digest["preview"] == "EMEA grew 12% in Q3."
    assert "EMEA grew" in digest["text"]
    ui._DIGEST_CACHE.clear()


def test_session_preview_skips_genie_result_blocks():
    class _Client:
        def list_session_items(self, session_id):
            fence = "```genie-viz\n{\"results\": []}\n```"
            return {
                "session_items": [
                    {"item_id": "1", "data": {"role": "user", "content": "Top regions?"}},
                    {"item_id": "2", "data": {"role": "assistant", "content": "EMEA leads.\n\n" + fence}},
                    {"item_id": "3", "data": {"role": "assistant", "content": fence}},
                ]
            }

    ui._DIGEST_CACHE.clear()
    digest = ui._session_digest(_Client(), "fence-1", "2026-08-28T12:00:00Z")
    assert digest["preview"] == "EMEA leads."
    ui._DIGEST_CACHE.clear()


def test_search_reads_transcripts_under_the_viewers_private_session_key(monkeypatch):
    from databricks_agentkit.runtime.auth import InvocationAuthPolicy

    read_keys = []

    class _KeyedClient(_FakeStateClient):
        def list_session_items(self, session_id):
            read_keys.append(session_id)
            return {"session_items": []}

    class _FakeAuth:
        def namespace(self, kind, value):
            return f"private-{kind}-{value}"

        def close(self):
            pass

    client = _client(monkeypatch, configured=True, session_id="s1")
    monkeypatch.setattr(ui, "_state_client", lambda: _KeyedClient())
    monkeypatch.setattr(ui.RequestAuthContext, "from_headers", classmethod(lambda cls, headers: _FakeAuth()))
    ui._DIGEST_CACHE.clear()
    client.app.auth_policy = InvocationAuthPolicy(user_required=True)

    body = client.get("/api/demo/sessions/search").json()

    assert body["managed"] is True
    assert read_keys and all(key.startswith("private-session-") for key in read_keys)
    ui._DIGEST_CACHE.clear()
