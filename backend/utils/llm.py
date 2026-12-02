import json
import os
from typing import Literal
from uuid import UUID, uuid4

from dotenv import load_dotenv
from fastapi import HTTPException, status
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_mistralai import ChatMistralAI
from langchain_ollama import ChatOllama
from langfuse import get_client, observe
from langgraph.types import Command
from sqlmodel import Session

import database.database as db
from app.models.llm import LLMCall, ModelDetails
from utils.retry import retry

load_dotenv()

langfuse = get_client()

MODELS = {
    "Google": ModelDetails(
        provider="Google",
        model_name="gemini-3.5-flash-lite",
        input_cost_per_million_tokens=0.30,
        output_cost_per_million_tokens=2.50,
    ),
    "Groq": ModelDetails(
        provider="Groq",
        model_name="openai/gpt-oss-120b",
        input_cost_per_million_tokens=0.15,
        output_cost_per_million_tokens=0.60,
    ),
    "Mistral": ModelDetails(
        provider="Mistral",
        model_name="ministral-3b-2512",
        input_cost_per_million_tokens=0.1,
        output_cost_per_million_tokens=0.1,
    ),
    "Ollama": ModelDetails(
        provider="Ollama",
        model_name=os.getenv("OLLAMA_MODEL", "llama3.2:1b"),
        input_cost_per_million_tokens=0.0,
        output_cost_per_million_tokens=0.0,
    ),
}


def get_llm(provider: str):

    if provider not in MODELS:
        raise ValueError(f"Unsupported provider: {provider}")

    model = MODELS[provider].model_name

    if provider == "Google":
        return ChatGoogleGenerativeAI(
            api_key=os.getenv("GOOGLE_API_KEY"),
            model=model,
            temperature=0.1,
        )

    elif provider == "Groq":
        return ChatGroq(
            api_key=os.getenv("GROQ_API_KEY"),
            model=model,
            temperature=0.1
        )

    elif provider == "Mistral":
        return ChatMistralAI(
            api_key=os.getenv("MISTRAL_API_KEY"),
            model=model,
            temperature=0.1,
        )

    elif provider == "Ollama":
        return ChatOllama(
            model=model,
            temperature=0.1,
            base_url=os.getenv("OLLAMA_BASE_URL","http://localhost:11434")
        )


def create_initial_llm_call(provider: str, model_name: str, question: str) -> UUID:
    with Session(db.engine) as session:
        doc = LLMCall(
            provider=provider,
            model_name=model_name,
            input=question,
        )
        session.add(doc)
        session.commit()
        session.refresh(doc)
        return doc.id


def update_llm_call(
    llm_call_id: UUID,
    output: str,
    input_tokens: int,
    output_tokens: int,
    time_taken: float,
    cost_usd: float,
):
    with Session(db.engine) as session:
        doc = session.get(LLMCall, llm_call_id)
        if doc:
            doc.output = output
            doc.input_tokens = input_tokens
            doc.output_tokens = output_tokens
            doc.time_taken = time_taken
            doc.cost_usd = cost_usd
            session.add(doc)
            session.commit()


def make_event(event: str, data: dict) -> str:
    return (
        f"event: {event}\n"
        f"data: {json.dumps(data)}\n\n"
    )


@observe()
@retry(max_retry=3)
async def generate(
    question: str | None = None,
    provider: str = "Ollama",
    action: Literal["create", "reject"] | None = None,
    thread_id: str | None = None,
    graph=None,
):
    if graph is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Graph is not initialized on app.state.graph.",
        )

    thread_id = thread_id or str(uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    # Resume a paused graph when resuming approval; otherwise start a new question run
    if question is None:
        state = await graph.aget_state(config)
        if not state or not state.interrupts:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="No pending human approval found for this thread_id.",
            )
        graph_input = Command(resume={"action": action})
    else:
        graph_input = {"question": question, "provider": provider}

    async for mode, chunk in graph.astream(
        graph_input,
        config=config,
        stream_mode=["custom", "updates"],
    ):
        if mode == "custom":
            yield chunk
        elif mode == "updates" and "__interrupt__" in chunk:
            interrupt_data = chunk["__interrupt__"][0].value
            yield make_event(
                "interrupt",
                {
                    "thread_id": thread_id,
                    "question": interrupt_data.get("question", ""),
                    "reason": interrupt_data.get("reason", ""),
                    "context": interrupt_data.get("context", ""),
                },
            )