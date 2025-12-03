from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from query_data import query  # ton fichier contenant la fonction query

# Définir l'application FastAPI
app = FastAPI(title="RAGBot API", version="1.0")

# Schéma pour la requête POST
class QuestionRequest(BaseModel):
    question: str

# Schéma pour la réponse
class AnswerResponse(BaseModel):
    answer: str

# Route principale
@app.post("/ask", response_model=AnswerResponse)
def ask_bot(request: QuestionRequest):
    try:
        res = query(request.question)
        return {"answer": res}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# Route test GET
@app.get("/")
def root():
    return {"message": "RAGBot API is running!"}
if __name__ == "__main__":
    import uvicorn
    import os
    uvicorn.run("app:app", host="0.0.0.0", port=int(os.environ.get("PORT", 8000)), reload=True)
