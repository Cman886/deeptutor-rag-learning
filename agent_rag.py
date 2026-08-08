# -*- coding: utf-8 -*-
"""
agent_rag.py —— Function Calling 版 RAG（让模型自主决定是否检索）
================================================
核心区别：之前的 RAG 是「固定流程」——用户提问就一定检索。
这个版本让 LLM 自己决定：这个问题要不要查知识库？查什么？

流程：
  1. 告诉模型它有一个工具 search_kb(query) 可以查知识库
  2. 模型判断：需要查 → 返回"工具调用请求"；不需要 → 直接回答
  3. 你的代码执行 search_kb，把检索结果喂回给模型
  4. 模型基于检索结果给出最终回答

这是 DeepTutor "agent-native 架构"的简化版——
RAG 不再是流程，而是模型手里的一个工具。

用法：
  python agent_rag.py "鸡蛋要放几个？"      ← 会触发检索
  python agent_rag.py "你好呀"               ← 不会触发检索，直接聊
"""

import os
import sys
import json
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mini_rag import (
    DASHSCOPE_API_KEY, LLM_MODEL, EMBED_MODEL, API_BASE,
    read_document, chunk_text, embed, cosine_similarity,
)


# ============ 索引（复用 mini_rag） ============
def build_index(doc_path="doc.txt"):
    text = read_document(doc_path)
    chunks = chunk_text(text)
    vectors = embed(chunks)
    return chunks, vectors


# ============ 工具定义（告诉模型有哪些工具） ============
# 这是 OpenAI 兼容的 tools 格式。每个工具描述：名字、作用、参数。
SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "search_kb",
        "description": "在知识库中检索与问题相关的资料片段。当用户的问题涉及文档里的具体信息时调用。",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "要检索的关键词或问题"
                }
            },
            "required": ["query"]
        }
    }
}

TOOLS = [SEARCH_TOOL]


# ============ 工具的实际实现 ============
def search_kb(query: str, chunks, vectors, top_k=3) -> str:
    """真正执行检索：把查询向量化，返回最相关的片段文本。"""
    q_vec = embed([query])[0]
    scored = sorted(
        [(cosine_similarity(q_vec, v), i) for i, v in enumerate(vectors)],
        key=lambda x: x[0], reverse=True,
    )
    results = []
    for score, i in scored[:top_k]:
        results.append(f"[片段{i + 1}] (相似度{score:.3f}) {chunks[i]}")
    return "\n\n".join(results) if results else "知识库中没有相关内容"


# ============ 调用千问（支持 tools） ============
def call_llm(messages, tools=None):
    """调用千问。如果传了 tools，模型可以选择返回工具调用请求。"""
    payload = {
        "model": LLM_MODEL,
        "messages": messages,
    }
    if tools:
        payload["tools"] = tools
    req = urllib.request.Request(
        f"{API_BASE}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {DASHSCOPE_API_KEY}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read().decode("utf-8"))


# ============ Agent 主循环 ============
def agent_chat(user_query: str, chunks, vectors):
    # 第 1 步：构造初始消息
    messages = [
        {"role": "system", "content": "你是一个智能助手，回答时严格基于知识库。\n"
            "规则：\n"
            "1. 用户问题涉及具体事实、做法、食材、步骤、数量等信息时，必须先调用 search_kb 工具查询知识库，禁止凭自己的常识直接回答。\n"
            "2. 只有纯闲聊（打招呼、问你是谁、简单寒暄）才可以直接回答，无需调用工具。\n"
            "3. 调用工具后，严格依据检索到的内容回答，不要补充知识库之外的信息。"},
        {"role": "user", "content": user_query},
    ]

    print(f"\n🤖 用户: {user_query}\n")

    # 第 2 步：让模型决定（可能调用工具，也可能直接回答）
    response = call_llm(messages, tools=TOOLS)
    msg = response["choices"][0]["message"]

    # 第 3 步：判断模型是否想调用工具
    if msg.get("tool_calls"):
        for call in msg["tool_calls"]:
            fn = call["function"]
            fn_name = fn["name"]
            args = json.loads(fn["arguments"] or "{}")
            print(f"🔧 模型决定调用工具: {fn_name}(query='{args.get('query', '')}')")

            # 执行工具
            result = search_kb(args.get("query", ""), chunks, vectors)

            # 把模型的消息 + 工具结果 加进对话历史
            messages.append(msg)          # 保留模型的工具调用请求
            messages.append({
                "role": "tool",
                "tool_call_id": call["id"],
                "content": result,
            })

        print(f"📚 检索到内容，喂回给模型...\n")

        # 第 4 步：把工具结果给模型，让它生成最终回答
        final = call_llm(messages)   # 注意：不带 tools，直接生成回答
        return final["choices"][0]["message"]["content"]
    else:
        # 模型直接回答了（不需要检索）
        print("💬 模型直接回答（未调用工具）")
        return msg["content"]


# ============ 主流程 ============
def main():
    if len(sys.argv) < 2:
        print("用法: python agent_rag.py \"你的问题\"")
        sys.exit(1)
    query = sys.argv[1]
    if not DASHSCOPE_API_KEY:
        print("❌ 请先设置 DASHSCOPE_API_KEY 环境变量。")
        sys.exit(1)

    print("📂 加载索引...")
    chunks, vectors = build_index()
    print(f"   就绪：{len(chunks)} 段\n")

    answer = agent_chat(query, chunks, vectors)

    print("=" * 60)
    print("📝 最终回答：")
    print(answer)
    print("=" * 60)


if __name__ == "__main__":
    main()
