# -*- coding: utf-8 -*-
"""
agent_langchain_rag.py —— LangChain Agent + 手写 RAG 集成
================================================
把 Agent 的 search_kb 工具接上真实 RAG（向量检索），
实现「LangChain Agent + 手写 RAG」结合。

search_kb 现在会：
  1. 读取本地文档（doc.txt）
  2. 切分 + 向量化（千问 embedding）
  3. 检索 query 最相关片段
  4. 返回给 Agent

用法：
  python agent_langchain_rag.py "番茄炒蛋用几个鸡蛋？每个50克，一共多少克？"
"""

import os
import re
import sys
import math
import json
import urllib.request
from datetime import datetime

from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

# ============ 配置 ============
DASHSCOPE_API_KEY = os.environ.get("DASHSCOPE_API_KEY", "")
LLM_MODEL = "qwen-plus"
EMBED_MODEL = "text-embedding-v4"
API_BASE = "https://dashscope.aliyuncs.com/compatible-mode/v1"
DOC_PATH = os.environ.get("RAG_DOC_PATH", "doc.txt")  # 知识文档路径


# ============ 手写 RAG 核心（复用 mini_rag 逻辑） ============
def _embed(texts):
    """调千问 embedding。"""
    payload = {"model": EMBED_MODEL, "input": texts}
    req = urllib.request.Request(
        f"{API_BASE}/embeddings",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {DASHSCOPE_API_KEY}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return [item["embedding"] for item in data["data"]]


def _chunk(text, size=200, overlap=30):
    """切分文本。"""
    chunks = []
    step = size - overlap
    i = 0
    while i < len(text):
        chunks.append(text[i:i + size])
        i += step
        if i >= len(text):
            break
    return [c for c in chunks if c.strip()]


def _cosine(a, b):
    """余弦相似度。"""
    if len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


# 索引缓存（避免每次工具调用都重新向量化）
_INDEX_CACHE = None


def _load_index():
    """加载文档索引（缓存）。"""
    global _INDEX_CACHE
    if _INDEX_CACHE is not None:
        return _INDEX_CACHE
    if not os.path.exists(DOC_PATH):
        return None
    text = open(DOC_PATH, encoding="utf-8").read()
    chunks = _chunk(text)
    vectors = _embed(chunks)
    _INDEX_CACHE = (chunks, vectors)
    return _INDEX_CACHE


@tool
def search_kb(query: str) -> str:
    """在企业知识库中检索与问题相关的资料片段。当问题涉及具体文档内容时使用。
    使用真实向量检索（手写 RAG）。"""
    index = _load_index()
    if index is None:
        return f"知识库文档 {DOC_PATH} 不存在，请先提供文档"
    chunks, vectors = index
    q_vec = _embed([query])[0]
    scored = sorted(
        [( _cosine(q_vec, v), i) for i, v in enumerate(vectors)],
        key=lambda x: x[0], reverse=True,
    )
    results = []
    for score, idx in scored[:3]:
        results.append(f"[片段{idx+1}](相似度{score:.3f}) {chunks[idx]}")
    return "\n\n".join(results)


@tool
def calculator(expression: str) -> str:
    """计算数学表达式。传入纯数学表达式，如 '3 * 50' 或 '3 * 70 + 2 * 120'。"""
    if not re.match(r"^[0-9+\-*/().\s]+$", expression):
        return "表达式包含非法字符"
    try:
        result = eval(expression, {"__builtins__": {}}, {})
        return f"{expression} = {result}"
    except Exception as e:
        return f"计算失败: {e}"


@tool
def current_time() -> str:
    """返回当前的日期和时间。"""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def build_agent():
    if not DASHSCOPE_API_KEY:
        print("请先设置 DASHSCOPE_API_KEY 环境变量")
        sys.exit(1)

    llm = ChatOpenAI(
        model=LLM_MODEL,
        api_key=DASHSCOPE_API_KEY,
        base_url=API_BASE,
        temperature=0,
    )

    tools = [search_kb, calculator, current_time]

    from langchain.agents import create_agent

    sys_prompt = (
        "你是一个智能助手，可以调用工具来回答问题。\n"
        "\n"
        "可用工具：\n"
        "- search_kb: 在企业知识库中做向量检索。\n"
        "- calculator: 数学计算。\n"
        "- current_time: 查时间。\n"
        "\n"
        "重要规则：\n"
        "- 用户问题涉及具体事实时，必须先调用 search_kb 检索知识库。\n"
        "- 只有纯闲聊才可以直接回答。\n"
    )

    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=sys_prompt,
    )
    return agent


def main():
    if len(sys.argv) < 2:
        print("用法: python agent_langchain_rag.py \"问题\"")
        sys.exit(1)
    question = " ".join(sys.argv[1:])
    agent = build_agent()
    print(f"\n🤖 用户: {question}\n")
    result = agent.invoke({"messages": [("user", question)]})
    messages = result.get("messages", [])
    if messages:
        last = messages[-1]
        if hasattr(last, "content"):
            print("\n📝 最终回答:")
            print(last.content)
        else:
            print("\n📝 结果:", messages)
    else:
        print("⚠️ 没有生成回答")


if __name__ == "__main__":
    main()