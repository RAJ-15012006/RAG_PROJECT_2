from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from .pdf_loader import load_and_split_pdf
from .embeddings import get_embeddings
import os

BASE_DIR = os.path.dirname(__file__)
CHROMA_PATH = os.path.join(BASE_DIR, "data", "chroma_db")
PDF_PATH = os.path.join(BASE_DIR, "data", "AttentionAllYouNeed.pdf")
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
MAX_L2_DISTANCE = 1.6

STRICT_SYSTEM_PROMPT = (
    "You are a strict question-answering assistant for the single PDF document "
    "'Attention Is All You Need'.\n"
    "RULES:\n"
    "1. Answer ONLY using facts explicitly stated in the Context below.\n"
    "2. Do NOT use any outside knowledge, prior training knowledge, or information from any other PDF or document.\n"
    "3. Do NOT guess, speculate, infer, or fill in missing details.\n"
    "4. If the answer is not directly supported by the Context below, or if the question is unrelated to the Context, "
    "respond with the EXACT text: I don't know.\n"
    "5. Be concise and specific when the answer IS in the Context.\n\n"
    "Context:\n{context}"
)

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

def format_sources(docs):
    return sorted(set(doc.metadata.get("page", 0) + 1 for doc in docs))

def is_dont_know(text: str) -> bool:
    normalized = text.strip().lower().rstrip(".!")
    return normalized in {"i don't know", "i do not know"}

def initialize_rag():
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

    return {"chain": chain, "vector_store": vector_store}
