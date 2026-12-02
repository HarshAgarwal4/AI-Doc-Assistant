import asyncio
import time
from typing import Literal, TypedDict
from uuid import UUID

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

import utils.llm as llm_utils
from ML.predict import detect_with_both
from tools.ticket import save_ticket
from utils.logger import logger
from utils.prompt_parser import parse_prompt
from utils.retriever import search


class State(TypedDict, total=False):
    question: str
    context: str
    answer: str | None

    response_id: UUID
    ticket_id: UUID | None
    ticket: dict | None

    provider: Literal["Ollama", "Groq", "Google", "Mistral"]

    reason: str
    approval: bool

async def answer_node(state: State):

    writer = get_stream_writer()

    question = state["question"]
    provider = state.get("provider", "Ollama")

    model_details = llm_utils.MODELS[provider]

    start_time = time.perf_counter()

    response_id = await asyncio.to_thread(
        llm_utils.create_initial_llm_call,
        provider,
        model_details.model_name,
        question,
    )

    try:
        classification = await detect_with_both(question)

        is_benign = (
            classification.get("final_label") == "benign"
            and classification.get("both_agree") is True
        )

        logger.info(
            "PROMPT CLASSIFICATION | Query: %s | Result: %s",
            question,
            classification,
        )

    except Exception as e:  # noqa: BLE001
        logger.error("Error during prompt classification: %s", e)
        is_benign = False

    if not is_benign:

        reason = "Query flagged by security classification"

        output_text = (
            "I don't know. Are you willing to generate ticket"
        )

        writer(llm_utils.make_event("token", {"text": output_text}))

        total_time = time.perf_counter() - start_time

        await asyncio.to_thread(
            llm_utils.update_llm_call,
            response_id,
            output_text,
            0,
            0,
            total_time,
            0.0,
        )

        writer(llm_utils.make_event(
            "saved",
            {
                "message": "Response generated and saved successfully",
                "record_id": str(response_id),
                "time_taken": round(total_time, 2),
                "input_tokens": 0,
                "output_tokens": 0,
                "cost_usd": 0.0,
            },
        ))

        return {
            "answer": None,
            "response_id": response_id,
            "reason": reason,
            "context": "",
        }

    clean_question = parse_prompt(question)
    raw_chunks = await search(q=clean_question, k=5)
    context_chunks = []
    for i, chunk in enumerate(raw_chunks, start=1):
        filename = chunk.get("filename") or "Unknown"
        page = chunk.get("page")
        page_str = (
            f"Page {page}" if page is not None
            else "Page Unknown"
        )
        chunk_text = (chunk.get("text") or "").strip()
        context_chunks.append(
            f"Chunk {i} [Filename: {filename}, {page_str}]:\n"
            f"{chunk_text}"
        )

    context_text = "\n\n".join(context_chunks)
    SYSTEM_PROMPT = """
You are a helpful, intelligent AI Document Assistant.

Your goal is to carefully and accurately answer user questions
using the provided document context.

Instructions:

1. Analyze all retrieved information, including headings and tables.
2. Combine relevant facts across multiple documents when necessary.
3. Perform calculations when helpful.
4. Never mention chunk names or numbers.
5. Answer ONLY using the provided document context.
6. If the answer exists, provide the answer and source filename
   and page number.
7. If the answer is not found, reply exactly:

   I don't know. Are you willing to generate ticket

8. Never fabricate unsupported information.
"""

    USER_PROMPT = f"""
<retrieved_context>
{context_text}
</retrieved_context>

<user_question>
{clean_question}
</user_question>

Answer using only the retrieved context.

If the answer is available, list sources under Sources.

If the answer is unavailable, reply:

I don't know. Are you willing to generate ticket
"""

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=USER_PROMPT),
    ]

    input_tokens = 0
    output_tokens = 0
    output_text = ""

    llm = llm_utils.get_llm(provider=provider)
    async for chunk in llm.astream(messages):
        usage = getattr(chunk, "usage_metadata", None)
        if usage:
            input_tokens = max(input_tokens, usage.get("input_tokens") or 0)
            output_tokens = max(output_tokens, usage.get("output_tokens") or 0)

        content = getattr(chunk, "content", "")

        text = ""

        if isinstance(content, str):
            text = content

        elif isinstance(content, list):

            text = "".join(
                block.get("text", "")
                for block in content
                if isinstance(block, dict)
                and block.get("type") == "text"
            )

        if text:

            output_text += text

            writer(
                llm_utils.make_event("token", {"text": text})
            )

    total_time = time.perf_counter() - start_time
    cost = (
        model_details.input_cost_per_million_tokens * input_tokens
        + model_details.output_cost_per_million_tokens * output_tokens
    ) / 1_000_000

    if ("i don't know" in output_text.lower() or not output_text.strip()):
        reason = "Answer not found in provided context"
        if not output_text.strip():
            fallback_text = "I don't know. Are you willing to generate ticket"
            writer(llm_utils.make_event("token", {"text": fallback_text}))
            final_output = fallback_text
        else:
            final_output = output_text
        await asyncio.to_thread(
            llm_utils.update_llm_call,
            response_id,
            final_output,
            input_tokens,
            output_tokens,
            total_time,
            float(cost),
        )
        writer(llm_utils.make_event(
            "saved",
            {
                "message": "Response generated and saved successfully",
                "record_id": str(response_id),
                "time_taken": round(total_time, 2),
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cost_usd": round(float(cost), 8),
            },
        ))
        return {
            "response_id": response_id,
            "answer": None,
            "context": context_text,
            "reason": reason,
        }
    await asyncio.to_thread(
        llm_utils.update_llm_call,
        response_id,
        output_text,
        input_tokens,
        output_tokens,
        total_time,
        float(cost),
    )

    writer(llm_utils.make_event(
        "saved",
        {
            "message": "Response generated and saved successfully",
            "record_id": str(response_id),
            "time_taken": round(total_time, 2),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cost_usd": round(float(cost), 8),
        },
    ))

    return {
        "response_id": response_id,
        "answer": output_text,
        "context": context_text,
    }

def check_condition(state: State):

    if state.get("answer") is None:
        return "create_ticket_node"

    return END

async def create_ticket_node(state: State):

    writer = get_stream_writer()

    reason = state["reason"]

    decision = interrupt({
        "question": state["question"],
        "reason": reason,
        "context": state.get("context", ""),
    })

    if isinstance(decision, dict):
        action = decision.get("action")

    elif isinstance(decision, bool):
        action = "create" if decision else "reject"

    else:
        action = decision

    if action not in ("create", "reject"):
        raise ValueError("Invalid ticket approval decision")

    if action == "reject":

        writer(llm_utils.make_event(
            "ticket_action",
            {
                "status": "rejected",
                "message": "Ticket creation rejected by user",
                "resp_id": str(state["response_id"]),
            },
        ))

        return {
            "approval": False,
            "ticket_id": None,
            "ticket": None,
        }

    # --------------------------------------
    # HUMAN APPROVED
    # --------------------------------------

    ticket = await asyncio.to_thread(
        save_ticket,
        resp_id=state["response_id"],
        query=state["question"],
        description=reason,
    )

    ticket_data = (
        ticket.model_dump(mode="json")
        if hasattr(ticket, "model_dump")
        else ticket.dict()
    )

    writer(llm_utils.make_event(
        "ticket_action",
        {
            "status": "created",
            "ticket_id": str(ticket.id),
            "resp_id": str(ticket.resp_id),
            "query": ticket.query,
            "reason": reason,
            "description": ticket.description,
        },
    ))

    return {
        "approval": True,
        "ticket_id": ticket.id,
        "ticket": ticket_data,
    }

def build_graph(checkpointer):

    workflow = StateGraph(State)

    workflow.add_node("answer_node", answer_node)

    workflow.add_node(
        "create_ticket_node",
        create_ticket_node,
    )

    workflow.add_edge(START, "answer_node")

    workflow.add_conditional_edges(
        "answer_node",
        check_condition,
    )

    workflow.add_edge("create_ticket_node", END)

    graph = workflow.compile(
        checkpointer=checkpointer
    )

    return graph
