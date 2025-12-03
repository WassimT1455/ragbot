import os
import shutil
import json
import hashlib
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from get_embedding_function import get_embeddings
from langchain_community.document_loaders import (
    PyPDFLoader, TextLoader, UnstructuredHTMLLoader, UnstructuredWordDocumentLoader
)
from PIL import Image
import pytesseract

# CONFIG
DATA_PATH = "data"
CHROMA_PATH = "chroma"
CHUNK_SIZE = 800  # ⚡ Réduit de 1200 → 800 (chunks plus petits = recherche plus rapide)
CHUNK_OVERLAP = 100  # ⚡ Réduit de 150 → 100
MAX_WORKERS = 4  # ⚡ Traitement parallèle des fichiers

# UTILS
def clear_db():
    if os.path.exists(CHROMA_PATH):
        shutil.rmtree(CHROMA_PATH)
        print("🧹 Base Chroma supprimée.")

def file_hash(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(8192):
            h.update(chunk)
    return h.hexdigest()

def get_indexed_files(db):
    try:
        collection = db._collection.get(include=["metadatas"], limit=None)
        indexed = {(m.get("source"), m.get("hash")) 
                   for m in collection.get("metadatas", []) 
                   if isinstance(m, dict) and m.get("source") and m.get("hash")}
        print(f"📦 {len(indexed)} fichiers déjà présents dans Chroma.")
        return indexed
    except Exception as e:
        print(f"⚠️ Erreur récupération fichiers indexés : {e}")
        return set()

def extract_text_from_image(image_path):
    try:
        return pytesseract.image_to_string(Image.open(image_path), lang="fra+eng").strip()
    except Exception as e:
        print(f"⚠️ OCR échoué pour {image_path}: {e}")
        return ""

# LOADERS
def load_file(path: str, hash_value: str):
    ext = os.path.splitext(path)[1].lower()
    name = os.path.basename(path)
    docs = []

    try:
        # Documents textuels
        if ext == ".pdf":
            docs = PyPDFLoader(path).load()
        elif ext in [".txt", ".md"]:
            docs = TextLoader(path, encoding="utf-8").load()
        elif ext == ".docx":
            docs = UnstructuredWordDocumentLoader(path).load()
        elif ext in [".html", ".htm"]:
            docs = UnstructuredHTMLLoader(path).load()
        
        # Images OCR
        elif ext in [".jpg", ".jpeg", ".png"]:
            print(f"🖼️ Extraction OCR depuis {name}...")
            if text := extract_text_from_image(path):
                docs = [Document(page_content=text, metadata={"source": name})]
            else:
                print(f"⚠️ Aucun texte détecté dans {name}.")
        
        # CSV - ⚡ Limite à 1000 lignes max pour éviter surcharge
        elif ext == ".csv":
            df = pd.read_csv(path, dtype=str).fillna("").head(1000)
            docs = [Document(
                page_content="\n".join(f"{col}: {row[col]}" for col in df.columns),
                metadata={"source": name, "row": i}
            ) for i, row in df.iterrows()]
        
        # Excel - ⚡ Limite par sheet
        elif ext == ".xlsx":
            for sheet, df in pd.read_excel(path, sheet_name=None, dtype=str).items():
                df = df.fillna("").head(1000)
                docs.extend([Document(
                    page_content=f"Sheet: {sheet}\n" + "\n".join(f"{c}: {row[c]}" for c in df.columns),
                    metadata={"source": name, "sheet": sheet, "row": i}
                ) for i, row in df.iterrows()])
        
        # JSON
        elif ext == ".json":
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                data = json.load(f)
            if isinstance(data, list):
                # ⚡ Limite à 1000 éléments
                docs = [Document(
                    page_content=json.dumps(item, ensure_ascii=False),
                    metadata={"source": name, "index": i}
                ) for i, item in enumerate(data[:1000])]
            else:
                docs = [Document(page_content=json.dumps(data), metadata={"source": name})]
        
        # Fallback texte brut
        else:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                docs = [Document(page_content=f.read(), metadata={"source": name})]

        # Ajoute hash et source
        for d in docs:
            d.metadata.update({"source": name, "hash": hash_value})

        print(f"✅ {name} chargé ({len(docs)} docs)")
        return docs
    
    except Exception as e:
        print(f"⚠️ Erreur sur {name}: {e}")
        return []

# PROCESSING
def split_documents(docs):
    chunks = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        add_start_index=True
    ).split_documents(docs)
    print(f"✂️ {len(chunks)} chunks générés")
    return chunks

def add_to_chroma(chunks, batch_size=100):
    """⚡ Ajout par batch pour meilleure performance"""
    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=get_embeddings())
    
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i+batch_size]
        db.add_documents(batch)
        print(f"💾 Batch {i//batch_size + 1}/{(len(chunks)-1)//batch_size + 1} ajouté ({len(batch)} chunks)")
    
    print(f"✅ {len(chunks)} chunks ajoutés à Chroma")

# ⚡ TRAITEMENT PARALLÈLE DES FICHIERS
def process_file(file_info):
    """Traite un fichier : hash + load"""
    path, filename = file_info
    filehash = file_hash(path)
    return filename, filehash, load_file(path, filehash)

# MAIN
def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true")
    parser.add_argument("--workers", type=int, default=MAX_WORKERS, help="Nombre de workers parallèles")
    args = parser.parse_args()

    if args.reset:
        clear_db()

    db = Chroma(persist_directory=CHROMA_PATH, embedding_function=get_embeddings())
    indexed = get_indexed_files(db)

    # ⚡ Collecte tous les fichiers à traiter
    files_to_process = []
    for root, _, files in os.walk(DATA_PATH):
        for f in files:
            if path := os.path.join(root, f):
                if os.path.isfile(path):
                    files_to_process.append((path, f))

    print(f"📂 {len(files_to_process)} fichiers trouvés")

    # ⚡ Traitement parallèle
    new_docs = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(process_file, file_info): file_info for file_info in files_to_process}
        
        for future in as_completed(futures):
            try:
                filename, filehash, docs = future.result()
                
                # Vérifier si déjà indexé
                if (filename, filehash) in indexed:
                    print(f"⏩ {filename} (hash identique) déjà présent, ignoré.")
                    continue
                
                new_docs.extend(docs)
                
            except Exception as e:
                file_info = futures[future]
                print(f"⚠️ Erreur traitement {file_info[1]}: {e}")

    if not new_docs:
        print("⚠️ Aucun nouveau document à traiter.")
        return

    print(f"📚 {len(new_docs)} nouveaux documents à découper et indexer")
    add_to_chroma(split_documents(new_docs))
    print("✅ Ingestion terminée !")

if __name__ == "__main__":
    main()