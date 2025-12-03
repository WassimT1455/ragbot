# embeddings.py
import os
import chromadb
from langchain_ollama import OllamaEmbeddings

def get_embeddings():
    return OllamaEmbeddings(
        model=os.getenv("OLLAMA_EMBEDDING_MODEL", "mxbai-embed-large")
    )
