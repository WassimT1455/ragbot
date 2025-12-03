import os
import re
import requests
from urllib.parse import quote_plus
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from get_embedding_function import get_embeddings

# CONFIG
load_dotenv()
CHROMA_PATH = os.getenv("CHROMA_PATH", "chroma")
MODEL_NAME = os.getenv("OLLAMA_MODEL", "mistral")
SERPER_KEY = os.getenv("SERPER_API_KEY")

PROMPT = """You are a helpful assistant. 
Use ALL available context (local data + web) to answer precisely.
If the context does not contain the answer, use web information from SERPER or Wikipedia.
If you still cannot find an answer, clearly say "I don't know".

CONTEXT: {context}
QUESTION: {question}
ANSWER:"""

# WIKIPEDIA
def wikipedia_search(question: str, lang="en"):
    try:
        r = requests.get(f"https://{lang}.wikipedia.org/w/api.php", 
                        params={"action": "query", "list": "search", "srsearch": question, 
                               "format": "json", "utf8": 1},
                        timeout=8, headers={"User-Agent": "Mozilla/5.0"})
        
        if r.status_code != 200 or not (hits := r.json().get("query", {}).get("search")):
            return None

        title = hits[0]["title"]
        s = requests.get(f"https://{lang}.wikipedia.org/api/rest_v1/page/summary/{quote_plus(title)}", 
                        timeout=8, headers={"User-Agent": "Mozilla/5.0"})
        
        if s.status_code == 200:
            d = s.json()
            return title, d.get("extract", ""), f"https://{lang}.wikipedia.org/wiki/{quote_plus(title)}"
    except Exception as e:
        print(f"⚠️ Wikipedia error: {e}")
    return None

# SERPER
def serper_search(query: str, n=6):
    if not SERPER_KEY:
        return []
    try:
        resp = requests.post("https://google.serper.dev/search",
                           headers={"X-API-KEY": SERPER_KEY, "Content-Type": "application/json"},
                           json={"q": query, "num": n}, timeout=10)
        
        if resp.status_code == 200:
            return [{"title": r.get("title", ""), "snippet": r.get("snippet", ""), "link": r.get("link", "")}
                   for r in resp.json().get("organic", []) if r.get("snippet")]
    except Exception as e:
        print(f"⚠️ Serper error: {e}")
    return []

# BUILD CONTEXT
def build_context(question: str, k=4):
    parts = []

    # Local Chroma
    try:
        db = Chroma(persist_directory=CHROMA_PATH, embedding_function=get_embeddings())
        if local_results := db.similarity_search_with_score(question, k=k):
            parts.append(f"📘 Local data:\n{chr(10).join(doc.page_content for doc, _ in local_results)}")
    except Exception as e:
        print(f"⚠️ Chroma error: {e}")

    # Wikipedia (FR puis EN)
    if wiki := (wikipedia_search(question, "fr") or wikipedia_search(question, "en")):
        parts.append(f"🌐 Wikipedia: {wiki[1]} (Source: {wiki[2]})")

    # Serper
    if serper_data := serper_search(question):
        parts.append(f"🔎 Web search:\n{chr(10).join(f'{r["title"]}: {r["snippet"]}' for r in serper_data)}")

    return "\n\n---\n\n".join(parts) if parts else "No relevant context found."

# QUERY
def query(question: str):
    context = build_context(question)
    model = OllamaLLM(model=MODEL_NAME)
    prompt = ChatPromptTemplate.from_template(PROMPT).format(context=context, question=question)
    res = model.invoke(prompt)
    return getattr(res, "content", str(res)).strip()

# CLI
if __name__ == "__main__":
    print("🔎 Mode interactif. Tape 'exit' pour quitter.")
    while True:
        try:
            if (q := input("\n❓ Question (or 'exit'): ").strip().lower()) in {"exit", "quit"}:
                break
            print(f"\n🤖 Réponse:\n\n{query(q)}")
        except (KeyboardInterrupt, Exception) as e:
            if isinstance(e, Exception) and not isinstance(e, KeyboardInterrupt):
                print(f"⚠️ Erreur: {e}")
            break