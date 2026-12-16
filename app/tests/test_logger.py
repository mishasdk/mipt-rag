import io
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from unittest.mock import Mock

import httpx
import pytest
from fastapi.testclient import TestClient

from src.data import DocumentLocation, Fragment
from src.logger import init_logger, request_id
from src.main import create_app
from src.search import ExternalFragment, WebSource
from src.search.agent import RagSearchAgent
from src.search.config import AgentSettings, LLMSettings
from src.search.llm import OpenAICompatibleLLM


@pytest.fixture
def logs(monkeypatch):
    monkeypatch.setenv("LOG_LEVEL", "INFO")
    init_logger()
    handler, = [h for h in logging.getLogger("src").handlers if h.name == "mipt-rag"]
    stream = io.StringIO()
    monkeypatch.setattr(handler, "stream", stream)
    return lambda: stream.getvalue().splitlines()


def test_logging_setup_and_health(logs, monkeypatch):
    create_app()
    with TestClient(create_app()) as client:
        client.get("/api/v1/health")
        response = client.get("/unknown?token=hidden")
    entry, = logs()
    assert entry.endswith("request_id=" + response.headers["X-Request-ID"])
    assert 'WARNING | main | "GET <unmatched> HTTP/1.1" 404 Not Found' in entry
    assert re.search(r"\d+\.\d{2} ms", entry)
    assert "hidden" not in entry
    assert request_id.get() is None
    with monkeypatch.context() as patch:
        patch.setenv("LOG_LEVEL", "debug")
        with TestClient(create_app()) as client:
            client.get("/api/v1/health")
        assert 'DEBUG   | main | "GET /api/v1/health HTTP/1.1" 200 OK' in logs()[-1]
    init_logger()


def test_parallel_requests_have_separate_ids(logs):
    barrier = Barrier(2)
    manager = Mock()

    def get_corpora():
        barrier.wait(timeout=5)
        logging.getLogger("src.data.storage").info("test.worker")
        return []

    manager.list_corpora.side_effect = get_corpora
    with TestClient(create_app(corpus_manager=manager)) as client, ThreadPoolExecutor(2) as pool:
        responses = list(pool.map(client.get, ["/api/v1/corpora"] * 2))
    ids = {r.headers["X-Request-ID"] for r in responses}
    assert len(ids) == 2
    for rid in ids:
        worker, request = [line for line in logs() if line.endswith("request_id=" + rid)]
        assert "data.storage | test.worker" in worker
        assert '"GET /api/v1/corpora HTTP/1.1" 200 OK' in request


@pytest.mark.parametrize("content", [None, "  ", [], [{"type": "text", "text": ""}]])
def test_llm_diagnostics_exclude_payloads(logs, content):
    def reply(request):
        return httpx.Response(200, json={
            "choices": [{"message": {"content": content, "reasoning": "secret-reasoning"}, "finish_reason": "length"}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 45, "total_tokens": 57},
        })

    retriever = Mock()
    retriever.retrieve.return_value = [
        Fragment("f", "secret-document", DocumentLocation("c", "d", "secret-name", "p"))
    ]
    with httpx.Client(transport=httpx.MockTransport(reply)) as http:
        llm = OpenAICompatibleLLM(LLMSettings(model="demo", api_key="secret-key"), client=http)
        app = create_app(corpus_manager=Mock(), search_agent=RagSearchAgent(retriever, llm))
        with TestClient(app) as client:
            res = client.post("/api/v1/search", json={"corpus_id": "c", "message": "secret-question"})
    assert res.status_code == 502
    assert res.json()["request_id"] == res.headers["X-Request-ID"]
    rows = logs()
    assert all(line.endswith("request_id=" + res.headers["X-Request-ID"]) for line in rows)
    assert "secret-" not in str(rows) + res.text
    event, = [row for row in rows if "llm.empty_content" in row]
    assert "finish_reason=length" in event and "total_tokens=57" in event
    assert "model=demo" in event and "provider_status=200" in event
    assert "502 Bad Gateway" in rows[-1]


def test_model_override_and_provider_failure_with_wikipedia(logs):
    partial = '{"complete":false,"claims":[{"text":"28 дней.","sources":["L1"]}]}'
    replies = iter([
        httpx.Response(200, json={"choices": [{"message": {"content": partial}}]}),
        httpx.Response(403, text="secret-body"),
        httpx.Response(403, text="secret-body"),
    ])
    retriever, wiki = Mock(), Mock()
    retriever.retrieve.return_value = [Fragment("id", "Отпуск", DocumentLocation("c", "d", "f", "p"))]
    wiki.search.return_value = [ExternalFragment("Текст", WebSource("https://ru.wikipedia.org/wiki/X"))]
    body = {"corpus_id": "c", "message": "Срок?", "allow_external": True, "model": "openai/gpt-4o-mini"}
    with httpx.Client(transport=httpx.MockTransport(lambda _: next(replies))) as http:
        llm = OpenAICompatibleLLM(LLMSettings(model="default"), client=http)
        agent = RagSearchAgent(retriever, llm, wiki, AgentSettings(rewrite_external_query=False))
        with TestClient(create_app(corpus_manager=Mock(), search_agent=agent)) as client:
            answer = client.post("/api/v1/search", json=body)
            failure = client.post("/api/v1/search", json=body)
    assert answer.status_code == 200 and answer.json()["message"] == "28 дней."
    assert failure.status_code == 502
    assert failure.json()["request_id"] == failure.headers["X-Request-ID"]
    assert "secret-body" not in str(logs()) + failure.text
    assert any("llm.failed model=openai/gpt-4o-mini" in row for row in logs())


def test_unexpected_error_does_not_log_exception_text(logs):
    manager = Mock()
    manager.list_corpora.side_effect = RuntimeError("secret-database-url")
    with TestClient(create_app(corpus_manager=manager)) as client:
        res = client.get("/api/v1/corpora")
    assert res.status_code == 500
    error, request = logs()
    assert "error_type=RuntimeError" in error and "corpora.py:" in error
    assert all(line.endswith("request_id=" + res.headers["X-Request-ID"]) for line in (error, request))
    assert "secret-" not in str(logs()) + res.text


def test_retry_logs_status_and_usage_without_provider_body(logs):
    replies = iter([
        httpx.Response(429, headers={"Retry-After": "0"}, text="secret-error"),
        httpx.Response(200, json={
            "choices": [{"message": {"content": "secret-answer"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 3},
        }),
    ])
    with httpx.Client(transport=httpx.MockTransport(lambda _: next(replies))) as http:
        llm = OpenAICompatibleLLM(LLMSettings(retries=1), client=http)
        assert llm.complete([{"role": "user", "content": "secret-question"}]) == "secret-answer"
    started, retry, completed = logs()
    assert "llm.started" in started
    assert "llm.retry" in retry and "provider_status=429" in retry
    assert "llm.completed" in completed and "attempt=2" in completed
    assert "completion_tokens=3" in completed and "finish_reason=stop" in completed
    assert "secret-" not in str(logs())


def test_server_and_app_share_plain_text_format(logs):
    create_app()
    logging.getLogger("uvicorn.error").info("Started server process [%d]", 42)
    logging.getLogger("src.search.llm").info("llm.started", extra={"fields": {"model": "demo\nline"}})
    server, app = logs()
    for line in (server, app):
        assert re.match(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d{3} MSK \| INFO    \| ", line)
        assert "mipt-rag" not in line and "request_id" not in line
    assert server.endswith("uvicorn.error | Started server process [42]")
    assert app.endswith(r"search.llm | llm.started model=demo\nline")
