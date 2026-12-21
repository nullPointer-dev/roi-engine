"""The shared LLM client: OpenAI-compatible, base URL from settings, key never leaked."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import ClassVar

import pytest

from roi_api.services.llm import LLMClient, LLMError, from_env, is_free

SECRET = "sk-or-v1-test-secret-never-shown"


class Fake(BaseHTTPRequestHandler):
    seen: ClassVar[list[dict[str, str]]] = []

    def _reply(self, status: int, body: dict) -> None:
        raw = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        if status == 429:
            self.send_header("Retry-After", "7")
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        Fake.seen.append({"path": self.path, "auth": self.headers.get("Authorization", "")})
        if self.path == "/key":
            self._reply(200, {"data": {"is_free_tier": True}})
        elif self.path == "/limited":
            self._reply(429, {"error": {"code": 429, "message": "Rate limit exceeded"}})
        else:
            self._reply(402, {"error": {"code": 402, "message": "Insufficient credits"}})

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/cut":  # promises more than it sends, then closes
            self.send_response(200)
            self.send_header("Content-Length", "1000")
            self.end_headers()
            self.wfile.write(b'{"choices": [')
            self.close_connection = True
            return
        if self.path == "/hangup":  # closes without a status line
            self.close_connection = True
            self.connection.shutdown(2)
            return
        self._reply(200, {"echo": body["model"]})

    def log_message(self, *args: object) -> None:
        pass


@pytest.fixture
def server() -> Iterator[str]:
    httpd = HTTPServer(("127.0.0.1", 0), Fake)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


def test_get_and_post_send_the_key_only_in_the_header(server: str):
    client = LLMClient(SECRET, base_url=server)
    assert client.get("/key").body == {"data": {"is_free_tier": True}}
    assert client.post("/chat", {"model": "x:free"}).body == {"echo": "x:free"}
    assert Fake.seen[-1]["auth"] == f"Bearer {SECRET}"
    assert SECRET not in Fake.seen[-1]["path"]


def test_errors_carry_status_and_message_but_never_the_key(server: str):
    client = LLMClient(SECRET, base_url=server)
    with pytest.raises(LLMError) as paid:
        client.get("/credits")
    assert paid.value.status == 402 and "Insufficient credits" in str(paid.value)
    with pytest.raises(LLMError) as limited:
        client.get("/limited")
    assert limited.value.status == 429 and limited.value.headers.get("Retry-After") == "7"
    for err in (paid.value, limited.value):
        assert SECRET not in str(err) and SECRET not in repr(err)
    assert SECRET not in repr(client)


def test_no_answer_and_no_key_are_errors_without_the_key():
    with pytest.raises(LLMError) as down:
        LLMClient(SECRET, base_url="http://127.0.0.1:9", timeout=1).get("/key")
    assert down.value.status == 0 and SECRET not in str(down.value)
    with pytest.raises(LLMError, match="no API key"):
        LLMClient(None).get("/key")
    with pytest.raises(LLMError, match="http"):
        LLMClient(SECRET, base_url="file:///etc").get("/passwd")


def test_a_connection_that_breaks_mid_answer_is_an_llm_error(server: str):
    """A reset or a cut-short answer is an LLMError like a timeout, so the judge's
    callers (Ask now among them) keep the item waiting instead of failing with a 500."""
    client = LLMClient(SECRET, base_url=server)
    for path in ("/cut", "/hangup"):
        with pytest.raises(LLMError) as broke:
            client.post(path, {"model": "x:free"})
        assert broke.value.status == 0 and SECRET not in str(broke.value)


def test_base_url_comes_from_the_environment(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LLM_BASE_URL", "https://other.example/v1")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    client = from_env()
    assert client.base_url == "https://other.example/v1" and client.api_key is None


def test_only_free_models_count_as_free():
    assert is_free("vendor/model:free") and is_free("openrouter/free")
    assert not is_free("vendor/model") and not is_free("openrouter/auto")
