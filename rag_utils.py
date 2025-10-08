from typing import List
import os
import re
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain.docstore.document import Document

_EMBED_MODEL = "text-embedding-3-small"

def normalize_filename(name: str, prefix: str) -> str:
    # faiss_indexes/{prefix}_{sanitized}
    base = re.sub(r"[^a-zA-Z0-9_\-\.]+", "_", (name or "").strip())
    path = os.path.join("faiss_indexes", f"{prefix}_{base}")
    os.makedirs(path, exist_ok=True)  # ensure dir exists for side files
    return path

def chunk_text(text: str, chunk_size: int = 300, chunk_overlap: int = 30) -> List[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return [c.strip() for c in splitter.split_text(text or "") if c.strip()]

def create_faiss_index(chunks: List[str], persist_path: str) -> FAISS:
    embeddings = OpenAIEmbeddings(model=_EMBED_MODEL)
    docs = [Document(page_content=c) for c in chunks]
    vs = FAISS.from_documents(docs, embeddings)
    vs.save_local(persist_path)
    return vs

def load_faiss_index(persist_path: str) -> FAISS:
    embeddings = OpenAIEmbeddings(model=_EMBED_MODEL)
    return FAISS.load_local(persist_path, embeddings, allow_dangerous_deserialization=True)
