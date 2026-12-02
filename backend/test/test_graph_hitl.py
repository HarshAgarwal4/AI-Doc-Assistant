import asyncio
import json
from collections.abc import Generator
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import HTTPException
from langchain_core.messages import AIMessageChunk
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, SQLModel, create_engine, select

from app.models.docModel import Document  # noqa: F401
from app.models.llm import ApprovalRequestModel, LLMCall, LLMRequestModel
from app.models.ticket import TicketModel
from main import app, ask_llm, get_page, resume_ask
from utils.graph import build_graph

test_engine = create_engine(
    "sqlite://",
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)


@pytest.fixture(autouse=True)
def setup_db_and_graph(monkeypatch: pytest.MonkeyPatch) -> Generator[Session, None, None]:
    SQLModel.metadata.drop_all(test_engine)
    SQLModel.metadata.create_all(test_engine)
    monkeypatch.setattr("database.database.engine", test_engine)
    monkeypatch.setattr("utils.llm.db.engine", test_engine)
    monkeypatch.setattr("tools.ticket.db.engine", test_engine)
    monkeypatch.setattr("main.engine", test_engine)
    app.state.graph = build_graph(InMemorySaver())
    with Session(test_engine) as session:
        yield session
    app.state.graph = None
    SQLModel.metadata.drop_all(test_engine)


@pytest.fixture(autouse=True)
def mock_graph_dependencies():
    with (
        patch("utils.graph.search", new_callable=AsyncMock) as mock_search,
        patch("utils.graph.detect_with_both", new_callable=AsyncMock) as mock_detect,
    ):
        mock_search.return_value = [
            {
                "text": "FastAPI is a modern web framework.",
                "filename": "fastapi.pdf",
                "page": 1,
                "score": 0.95,
            }
        ]
        mock_detect.return_value = {
            "query": "test",
            "svm": "benign",
            "naive_bayes": "benign",
            "final_prediction": 0,
            "final_label": "benign",
            "both_agree": True,
        }
        yield mock_search, mock_detect


class MockChunk(AIMessageChunk):
    def __init__(self, content: str, input_tokens: int = 12, output_tokens: int = 6):
        super().__init__(content=content)
        self.usage_metadata = {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
        }


class MockAnswerLLM:
    def __init__(self, chunks: list[str]):
        self.chunks = chunks

    async def astream(self, messages):
        for text in self.chunks:
            yield MockChunk(text)


def _parse_sse(raw_text: str) -> list[tuple[str, dict]]:
    events = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = "message"
        data_str = ""
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line[6:].strip()
            elif line.startswith("data:"):
                data_str = line[5:].strip()
        if data_str:
            events.append((event_name, json.loads(data_str)))
    return events


async def _collect_streaming_response(resp) -> str:
    chunks = []
    async for chunk in resp.body_iterator:
        if isinstance(chunk, bytes):
            chunks.append(chunk.decode("utf-8"))
        else:
            chunks.append(chunk)
    return "".join(chunks)


def _fake_request():
    return SimpleNamespace(app=app)


def test_page_contains_approval_ui():
    response = get_page()
    assert response.status_code == 200
    body = response.body.decode("utf-8")
    assert "approval-container" in body
    assert "approve-btn" in body
    assert "reject-btn" in body
    assert "/ask/resume" in body
    assert "ticket_action" in body


def test_ask_answer_found_streams_tokens_and_saved(setup_db_and_graph: Session):
    async def run():
        resp = await ask_llm(
            LLMRequestModel(question="What is FastAPI?", provider="Ollama"),
            _fake_request(),
        )
        return await _collect_streaming_response(resp)

    with patch("utils.llm.get_llm", return_value=MockAnswerLLM(["FastAPI ", "is fast."])):
        raw_sse = asyncio.run(run())

    events = _parse_sse(raw_sse)
    event_names = [name for name, _ in events]
    assert "token" in event_names
    assert "saved" in event_names
    assert "interrupt" not in event_names

    calls = setup_db_and_graph.exec(select(LLMCall)).all()
    assert len(calls) == 1
    assert calls[0].output == "FastAPI is fast."
    assert setup_db_and_graph.exec(select(TicketModel)).all() == []


def test_ask_idk_does_not_duplicate_and_resumes_create(setup_db_and_graph: Session):
    idk_msg = "I don't know. Are you willing to generate ticket"

    async def run_ask():
        resp = await ask_llm(
            LLMRequestModel(question="Unknown topic?", provider="Ollama"),
            _fake_request(),
        )
        return await _collect_streaming_response(resp)

    with patch("utils.llm.get_llm", return_value=MockAnswerLLM([idk_msg])):
        ask_sse = asyncio.run(run_ask())

    events = _parse_sse(ask_sse)
    token_text = "".join(data["text"] for name, data in events if name == "token")
    assert token_text == idk_msg

    interrupt_events = [data for name, data in events if name == "interrupt"]
    assert len(interrupt_events) == 1
    thread_id = interrupt_events[0]["thread_id"]
    assert setup_db_and_graph.exec(select(TicketModel)).all() == []

    async def run_resume():
        resp = await resume_ask(
            ApprovalRequestModel(thread_id=thread_id, action="create"),
            _fake_request(),
        )
        return await _collect_streaming_response(resp)

    resume_sse = asyncio.run(run_resume())
    resume_events = _parse_sse(resume_sse)
    ticket_events = [data for name, data in resume_events if name == "ticket_action"]
    assert len(ticket_events) == 1
    assert ticket_events[0]["status"] == "created"

    tickets = setup_db_and_graph.exec(select(TicketModel)).all()
    assert len(tickets) == 1
    assert str(tickets[0].id) == ticket_events[0]["ticket_id"]


def test_ask_idk_interrupt_and_resume_reject(setup_db_and_graph: Session):
    async def run_ask():
        resp = await ask_llm(
            LLMRequestModel(question="Another unknown topic?", provider="Ollama"),
            _fake_request(),
        )
        return await _collect_streaming_response(resp)

    with patch("utils.llm.get_llm", return_value=MockAnswerLLM(["I don't know."])):
        ask_sse = asyncio.run(run_ask())

    events = _parse_sse(ask_sse)
    thread_id = next(data["thread_id"] for name, data in events if name == "interrupt")

    async def run_resume():
        resp = await resume_ask(
            ApprovalRequestModel(thread_id=thread_id, action="reject"),
            _fake_request(),
        )
        return await _collect_streaming_response(resp)

    resume_sse = asyncio.run(run_resume())
    resume_events = _parse_sse(resume_sse)
    ticket_events = [data for name, data in resume_events if name == "ticket_action"]
    assert len(ticket_events) == 1
    assert ticket_events[0]["status"] == "rejected"
    assert setup_db_and_graph.exec(select(TicketModel)).all() == []


def test_resume_unknown_thread_returns_404():
    async def run_resume():
        await resume_ask(
            ApprovalRequestModel(thread_id="non-existent-thread", action="create"),
            _fake_request(),
        )

    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(run_resume())
    assert exc_info.value.status_code == 404
