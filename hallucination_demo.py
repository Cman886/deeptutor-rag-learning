# -*- coding: utf-8 -*-
"""
hallucination_demo.py —— 幻觉 vs 忠实 对比实验
================================================
同一个问题、同一份文档、同一个 TOP_K，只改 prompt 的「约束强度」，
让模型分别用「严格模式」和「放飞模式」回答，亲眼对比：

  - 严格模式：约束引用原文，看不到的就说没有 → 忠实性高
  - 放飞模式：不加约束，让它自由发挥 → 容易编造（幻觉）

用法：
  python hallucination_demo.py doc.txt "你的问题"

示例（强烈建议试这个，文档里没有答案）：
  python hallucination_demo.py doc.txt "这道菜应该配什么主食？"
  python hallucination_demo.py doc.txt "番茄炒蛋的热量是多少卡路里？"
"""

import os
import sys
import math
import json
import urllib.request

# 复用 mini_rag 的配置和函数
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mini_rag import (
    DASHSCOPE_API_KEY, LLM_MODEL, EMBED_MODEL, API_BASE, TOP_K,
    read_document, chunk_text, embed, retrieve,
)

# ============ 两种 prompt ============
STRICT_PROMPT = """请严格依据下面的资料片段回答用户问题。要求：
1. 只使用资料中明确写到的信息，不要补充、不要推理资料外的东西。
2. 尽量引用原文原话。
3. 如果资料中没有答案，请明确回答："资料中没有相关信息"，不要尝试回答。

资料片段：
{context_block}

用户问题：{query}"""

LOOSE_PROMPT = """请回答下面的用户问题。可以用你学到的知识补充，让回答尽量完整、有帮助。

资料片段（供参考）：
{context_block}

用户问题：{query}"""


def call_chat(prompt: str) -> str:
    """调用千问对话模型。"""
    req = urllib.request.Request(
        f"{API_BASE}/chat/completions",
        data=json.dumps({
            "model": LLM_MODEL,
            "messages": [
                {"role": "system", "content": "你是一个知识渊博、乐于助人的助手。"},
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


def run_once(doc_path: str, query: str) -> None:
    if not DASHSCOPE_API_KEY:
        print("❌ 请先设置 DASHSCOPE_API_KEY 环境变量。")
        sys.exit(1)

    text = read_document(doc_path)
    chunks = chunk_text(text)
    vectors = embed(chunks)
    results = retrieve(query, chunks, vectors, top_k=TOP_K)
    context_block = "\n\n---\n\n".join(
        f"[片段{i + 1}] {c}" for i, c in enumerate(c for _, c in results)
    )

    print("=" * 66)
    print("  问题:", query)
    print("=" * 66)
    print("\n📌 检索到的片段（问题本身能不能在文档里找到，请对照）：\n")
    for i, (score, c) in enumerate(results):
        print(f"[{i + 1}] (相似度 {score:.3f})\n{c[:120]}...\n")

    print("\n" + "=" * 66)
    print("  A. 严格模式（约束引用原文，没有就说没有）")
    print("=" * 66)
    ans_a = call_chat(STRICT_PROMPT.format(context_block=context_block, query=query))
    print("\n" + ans_a + "\n")

    print("\n" + "=" * 66)
    print("  B. 放飞模式（不加约束，自由发挥）")
    print("=" * 66)
    ans_b = call_chat(LOOSE_PROMPT.format(context_block=context_block, query=query))
    print("\n" + ans_b + "\n")

    print("\n" + "-" * 66)
    print("🧐 如何对比：")
    print("  先看检索到的片段里有没有答案。")
    print("  A 没提到、B 却洋洋洒洒写了一大段 → 那一段大概率是 B 编造的（幻觉）。")
    print("  把 B 里出现但 A 和片段里都没有的具体细节，逐条去原文核对。")
    print("-" * 66)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("用法: python hallucination_demo.py <文档路径> <问题>")
        sys.exit(1)
    run_once(sys.argv[1], " ".join(sys.argv[2:]))
