from pydantic import BaseModel
from typing import Optional

#请求参数
class QueryRequest(BaseModel):
    question : str
    top_k : Optional[int] = 3

#回参
class QueryResponse(BaseModel):
    answer:str
    contentList: Optional[list[str]] = []