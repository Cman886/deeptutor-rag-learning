# -*- coding: utf-8 -*-
"""
rag_server.py —— 把 mini_rag 包成 FastAPI HTTP 服务
================================================
让你手写的 RAG 变成一个别人能通过接口调用的服务。

启动：
  python rag_server.py

然后用浏览器或工具访问：
  GET  http://127.0.0.1:8000/            → 服务信息
  POST http://127.0.0.1:8000/query       → 问问题

POST /query 请求体示例：
  {
    "query": "番茄炒蛋要放几个鸡蛋？",
    "top_k": 3
  }

返回：
  {
    "answer": "回答内容",
    "retrieved_chunks": ["片段1", "片段2", ...],
    "chunk_count": 3
  }
"""

import os
import sys
import math
import json
import urllib.request

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import uvicorn

# 复用 mini_rag 的逻辑
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mini_rag import (
    DASHSCOPE_API_KEY, LLM_MODEL, EMBED_MODEL, API_BASE,
    read_document, chunk_text, embed, cosine_similarity,
)

# ============ 配置 ============
DOC_PATH = os.environ.get("RAG_DOC_PATH", "doc.txt")   # 用环境变量指定文档，默认 doc.txt
PORT = int(os.environ.get("RAG_PORT", "8002"))           # 用环境变量指定端口，默认 8002（避开 8000/8001）
TOP_K = 3
# ============================


class QueryRequest(BaseModel):
    query: str
    top_k: int = 3


class QueryResponse(BaseModel):
    answer: str
    retrieved_chunks: list[str]
    chunk_count: int


# ---------- 检索核心（复用 mini_rag 的逻辑） ----------
class MiniRAG:
    """把索引 + 检索 + 生成 封装成一个可复用对象。"""

    def __init__(self, doc_path: str, top_k: int = 3):
        self.doc_path = doc_path
        self.top_k = top_k
        self.load()

    def load(self):
        """读文档 → 切分 → 向量化，一次性建好索引。"""
        text = read_document(self.doc_path)
        self.chunks = chunk_text(text)
        self.vectors = embed(self.chunks)
        print(f"✅ 索引就绪：{len(self.chunks)} 段，向量维度 {len(self.vectors[0])}")

    def retrieve(self, query: str, top_k: int | None = None):
        """向量检索 top_k 个最相关片段。"""
        k = top_k or self.top_k
        q_vec = embed([query])[0]
        scored = sorted(
            [(cosine_similarity(q_vec, v), c) for v, c in zip(self.vectors, self.chunks)],
            key=lambda x: x[0], reverse=True,
        )
        return scored[:k]

    def answer(self, query: str, top_k: int | None = None):
        """完整回答：检索 + 生成。"""
        k = top_k or self.top_k
        results = self.retrieve(query, k)
        chunks = [c for _, c in results]
        answer = generate(query, chunks)
        return answer, chunks


# ---------- 生成（复用 mini_rag 的 generate） ----------
def generate(query: str, contexts: list[str]) -> str:
    context_block = "\n\n---\n\n".join(f"[片段{i + 1}] {c}" for i, c in enumerate(contexts))
    prompt = f"""请根据下面的资料片段回答用户问题。

回答要求：
1. 如果资料中包含答案或相关信息，请直接回答，可以适当从资料中提取和组织，不要拒绝回答。
2. 如果资料中只能找到部分信息，请基于已有信息回答，并说明资料未覆盖的部分。
3. 只有当资料中确实完全找不到任何相关信息时，才回答"资料中没有相关信息"。
4. 不要编造资料中不存在的具体细节（如数字、步骤、食材）。

资料片段：
{context_block}

用户问题：{query}"""
    req = urllib.request.Request(
        f"{API_BASE}/chat/completions",
        data=json.dumps({
            "model": LLM_MODEL,
            "messages": [
                {"role": "system", "content": "你是一个严谨的知识库问答助手，基于给定资料回答，但不要过度保守地拒绝回答资料中实际包含的信息。"},
                {"role": "user", "content": prompt},
            ],
        }).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {DASHSCOPE_API_KEY}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]


# ---------- FastAPI 应用 ----------
class UTF8JSONResponse(JSONResponse):
    """强制响应带 charset=utf-8，避免 Windows 客户端按错误编码解析中文。"""
    media_type = "application/json; charset=utf-8"


app = FastAPI(title="Mini RAG Server", version="1.0.0", default_response_class=UTF8JSONResponse)
rag = MiniRAG(DOC_PATH, top_k=TOP_K)


@app.get("/")
def root():
    return {
        "service": "Mini RAG",
        "status": "running",
        "chunks_indexed": len(rag.chunks),
        "doc": rag.doc_path,
    }


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="query 不能为空")
    try:
        answer, chunks = rag.answer(req.query, req.top_k)
        return QueryResponse(
            answer=answer,
            retrieved_chunks=chunks,
            chunk_count=len(chunks),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    if not DASHSCOPE_API_KEY:
        print("❌ 请先设置 DASHSCOPE_API_KEY 环境变量。")
        sys.exit(1)
    print(f"📄 文档: {DOC_PATH}")
    print(f"🚀 服务启动: http://127.0.0.1:{PORT}")
    print(f"   接口: POST /query   示例: curl -X POST http://127.0.0.1:{PORT}/query -H 'Content-Type: application/json' -d '{{\"query\":\"番茄炒蛋要放几个鸡蛋？\"}}'")
    uvicorn.run(app, host="127.0.0.1", port=PORT)
