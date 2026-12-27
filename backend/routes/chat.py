from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from ..models.chat import ChatRequest
from ..rag_pipeline import format_docs, format_sources, is_dont_know, parse_requested_pages, MAX_L2_DISTANCE
import json
import asyncio
import re

router = APIRouter()
rag_data = None

def clean_response(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

async def stream_response(question: str):
    try:
        if rag_data is None:
            raise RuntimeError("RAG not initialized")

        chain = rag_data["chain"]
        vector_store = rag_data["vector_store"]
        pages_by_num = rag_data["pages_by_num"]

        requested_pages = parse_requested_pages(question)
        if requested_pages:
            docs = [pages_by_num[p] for p in requested_pages if p in pages_by_num]
        else:
            results = await asyncio.to_thread(vector_store.similarity_search_with_score, question, 5)
            docs = [doc for doc, score in results if score <= MAX_L2_DISTANCE]

        if not docs:
            answer = "I don't know."
            sources = []
        else:
            context = format_docs(docs)
            full = ""
            async for chunk in chain.astream({"context": context, "input": question}):
                full += chunk

            answer = clean_response(full)
            if is_dont_know(answer):
                answer = "I don't know."
                sources = []
            else:
                sources = format_sources(docs)

        yield f"data: {json.dumps({'type': 'answer', 'content': answer})}\n\n"
        yield f"data: {json.dumps({'type': 'sources', 'content': sources})}\n\n"
        yield "data: [DONE]\n\n"

    except Exception as e:
        yield f"data: {json.dumps({'type': 'error', 'content': str(e)})}\n\n"

@router.post("/chat")
async def chat(request: ChatRequest):
    if not request.question:
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    return StreamingResponse(stream_response(request.question), media_type="text/event-stream")
