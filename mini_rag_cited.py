# -*- coding: utf-8 -*-
"""
mini_rag_cited.py —— 带引用溯源的最小 RAG
================================================
在 mini_rag.py 基础上新增「引用溯源」：
回答时要求模型在每句话/每个结论后标注来源片段序号，
例如 [1][2]。这样你可以逐条核对回答是否真的基于文档。

这是 DeepTutor v1.5.5 的「RAG 引用可溯源」的简化实现，
也是生产级 RAG 防幻觉的重要手段。

用法：
  python mini_rag_cited.py doc.txt "番茄炒蛋要放几个鸡蛋？"
"""

import os
import sys
import json
import urllib.request

# 复用 mini_rag 的配置与函数
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mini_rag import (
    DASHSCOPE_API_KEY, LLM_MODEL, EMBED_MODEL, API_BASE, TOP_K,
    read_document, chunk_text, embed, retrieve,
)


def generate_with_citations(query: str, contexts: list[str]) -> str:
    """让模型回答时标注来源片段序号。"""
    context_block = "\n\n---\n\n".join(
        f"[片段{i + 1}]\n{c}" for i, c in enumerate(contexts)
    )
    prompt = f"""请根据下面的资料片段回答用户问题。要求：
1. 只使用资料中明确写到的信息，不要补充资料外内容。
2. 每一句结论后面，用方括号标注它来自哪个片段，例如 [1] 或 [1][2]。
3. 如果资料中没有答案，请直接说"资料中没有相关信息"。

资料片段：
{context_block}

用户问题：{query}

请用带引用的格式回答。"""

    req = urllib.request.Request(
        f"{API_BASE}/chat/completions",
        data=json.dumps({
            "model": LLM_MODEL,
            "messages": [
                {"role": "system", "content": "你是一个严谨的知识库问答助手，只依据给定资料回答，并标注引用来源。"},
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


def main():
    if len(sys.argv) < 3:
        print("用法: python mini_rag_cited.py <文档路径> <问题>")
        sys.exit(1)
    doc_path, query = sys.argv[1], " ".join(sys.argv[2:])
    if not DASHSCOPE_API_KEY:
        print("❌ 请先设置 DASHSCOPE_API_KEY 环境变量。")
        sys.exit(1)

    text = read_document(doc_path)
    chunks = chunk_text(text)
    vectors = embed(chunks)
    results = retrieve(query, chunks, vectors, top_k=TOP_K)

    print(f"检索到 {len(results)} 个片段：")
    for i, (score, c) in enumerate(results):
        print(f"\n[片段{i + 1}] 相似度 {score:.3f}\n{c}")

    print("\n" + "=" * 60)
    answer = generate_with_citations(query, [c for _, c in results])
    print("📝 回答（带引用）：\n")
    print(answer)
    print("\n" + "=" * 60)
    print("🧐 核对方法：回答里的 [1][2] 应该对应上面的片段号。")
    print("如果某句标了 [1] 但片段1里找不到对应内容 → 那是没遵守约束。")
    print("如果回答里出现没有 [n] 标注的结论 → 那可能是幻觉。")
    print("=" * 60)


if __name__ == "__main__":
    main()
