from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from .pdf_loader import load_and_split_pdf
from .embeddings import get_embeddings
import os
import re

BASE_DIR = os.path.dirname(__file__)
CHROMA_PATH = os.path.join(BASE_DIR, "data", "chroma_db")
PDF_PATH = os.path.join(BASE_DIR, "data", "AttentionAllYouNeed.pdf")
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
MAX_L2_DISTANCE = 1.6
MAX_CONTEXT_CHARS = 20000

STRICT_SYSTEM_PROMPT = (
    "You are a strict question-answering assistant for the single PDF document "
    "'Attention Is All You Need'.\n"
    "RULES:\n"
    "1. Answer ONLY using facts explicitly stated in the Context below.\n"
    "2. Do NOT use any outside knowledge, prior training knowledge, or information from any other PDF or document.\n"
    "3. Do NOT guess, speculate, infer, or fill in missing details.\n"
    "4. If the user asks what is on specific page(s) or asks for an overview/summary of requested page(s), "
    "give a clear, concise page-by-page overview using ONLY the provided Context for those page(s).\n"
    "5. If the answer is not directly supported by the Context below, or if the question is unrelated to the Context, "
    "respond with the EXACT text: I don't know.\n"
    "6. Be concise and specific when the answer IS in the Context.\n\n"
    "Context:\n{context}"
)

def parse_requested_pages(question: str):
    """Extract 1-indexed page numbers mentioned in a question (supports lists and ranges)."""
    pages = set()
    pattern = re.compile(
        r'\b(?:pages?|pgs?\.?|p\.?)\s*#?\s*((?:\d+\s*(?:[-–—]|to|through)\s*\d+|\d+)(?:\s*(?:,|&|and)\s*(?:(?:pages?|pgs?\.?|p\.?)\s*#?\s*)?(?:\d+\s*(?:[-–—]|to|through)\s*\d+|\d+))*)',
        re.IGNORECASE,
    )
    for match in pattern.finditer(question):
        expr = match.group(1)
        for part in re.split(r'\s*(?:,|&|and)\s*', expr, flags=re.IGNORECASE):
            part = re.sub(r'^(?:pages?|pgs?\.?|p\.?)\s*#?\s*', '', part.strip(), flags=re.IGNORECASE)
            range_match = re.match(r'^(\d+)\s*(?:[-–—]|to|through)\s*(\d+)$', part, flags=re.IGNORECASE)
            if range_match:
                start, end = int(range_match.group(1)), int(range_match.group(2))
                if start <= end:
                    pages.update(range(start, end + 1))
                else:
                    pages.update(range(end, start + 1))
            elif part.isdigit():
                pages.add(int(part))
    return sorted(pages)

def format_docs(docs, max_chars: int = MAX_CONTEXT_CHARS):
    parts = []
    total = 0
    for doc in docs:
        page_num = doc.metadata.get("page", 0) + 1
        chunk = f"--- Page {page_num} ---\n{doc.page_content.strip()}"
        if total + len(chunk) > max_chars and parts:
            remaining = max_chars - total
            if remaining > 200:
                parts.append(chunk[:remaining] + "...")
            break
        parts.append(chunk)
        total += len(chunk)
    return "\n\n".join(parts)

def format_sources(docs):
    return sorted(set(doc.metadata.get("page", 0) + 1 for doc in docs))

def is_dont_know(text: str) -> bool:
    normalized = text.strip().lower().rstrip(".!")
    return normalized in {"i don't know", "i do not know"}

def initialize_rag():
    page_docs = PyPDFLoader(PDF_PATH).load()
    pages_by_num = {doc.metadata.get("page", idx) + 1: doc for idx, doc in enumerate(page_docs)}
    chunks = load_and_split_pdf(PDF_PATH)
    embeddings = get_embeddings()

    if os.path.exists(CHROMA_PATH) and os.listdir(CHROMA_PATH):
        vector_store = Chroma(persist_directory=CHROMA_PATH, embedding_function=embeddings)
    else:
        vector_store = Chroma.from_documents(documents=chunks, embedding=embeddings, persist_directory=CHROMA_PATH)

    groq_model = os.getenv("GROQ_MODEL") or DEFAULT_GROQ_MODEL
    llm = ChatGroq(model=groq_model, api_key=os.getenv("GROQ_API_KEY"), temperature=0)

    prompt = ChatPromptTemplate.from_messages([
        ("system", STRICT_SYSTEM_PROMPT),
        ("human", "{input}"),
    ])

    chain = prompt | llm | StrOutputParser()

    return {"chain": chain, "vector_store": vector_store, "pages_by_num": pages_by_num}
