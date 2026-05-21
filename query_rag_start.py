from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
import uvicorn
from sentence_transformers import SentenceTransformer
from chromadb.utils import embedding_functions
import chromadb
import openai
import os
from schemas import QueryRequest,QueryResponse
from rag_core import init_vector_env,ask_question

app = FastAPI(title="RAG Service")

@app.post("/v1/rag",response_model=QueryResponse)
def rag_query(request: QueryRequest):
    try:
        init_vector_env()
        answer,contentList = ask_question(request.question,request.top_k)
        return QueryResponse(answer=answer,contentList=contentList)
    except Exception as e:
        raise HTTPException(status_code=500,detail=str(e))

if __name__=="__main__":
    print("rag接口服务启动")
    uvicorn.run(app,host="127.0.0.1",port=8000)

