# -*- coding: utf-8 -*-
"""
mini_rag_advanced2.py —— 查询改写 + 重排序（改进版：改写带文档主题）
================================================
在 mini_rag_advanced.py 基础上改进了查询改写：
改写时把文档开头喂给 LLM，避免模糊问题改写跑偏（如"好吃"→"零食推荐"）。
其余逻辑（多路检索 + 重排序 + 生成）与原版一致。
================================================
在混合检索的基础上加两个生产级优化：

  ① 查询改写（Query Rewriting）
     用户问题太短/太口语/太模糊 → 让 LLM 改写成多个更清晰的查询 → 分别检索 → 合并
     对应 DeepTutor 的 smart_retriever._generate_queries()

  ② 重排序（Reranking）
     召回阶段多召回（top-k），再用 LLM 当裁判对每个片段打相关度分 → 精排取最相关
     对应生产级 RAG 的「召回 50 → 精排 5」

用法：
  python mini_rag_advanced.py doc.txt "你的问题"
"""

import os
import sys
import math
import json
import urllib.request

# 复用 mini_rag 的配置与函数
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mini_rag import (
    DASHSCOPE_API_KEY, LLM_MODEL, EMBED_MODEL, API_BASE,
    read_document, chunk_text, embed, cosine_similarity,
)

# 混合检索里的 BM25 和 RRF
from mini_rag_hybrid import BM25, rrf_fuse

# ============ 配置 ============
TOP_K = 3          # 最终生成用的片段数
RECALL_K = 6       # 召回阶段多召回多少（之后精排）


# ============ ① 查询改写 ============
def rewrite_query(query: str, chunks: list[str], n: int = 3) -> list[str]:
    """让 LLM 把用户问题改写成 n 个查询。改写时提供文档主题，避免改写跑偏。"""
    # 取前两段拼成"文档主题预览"，让 LLM 知道这是关于什么的文档
    doc_preview = " ".join(c[:100] for c in chunks[:2])
    prompt = f"""下面是一份文档的开头内容，请先理解这份文档是关于什么的：

文档预览：
{doc_preview}

现在请把下面的用户问题改写成 {n} 个不同的搜索查询，用于在这份文档中检索。
要求：
- 每个查询聚焦原问题的不同侧面
- 必须贴合这份文档的主题，不要跑到文档没涉及的方向
- 更具体、更像搜索引擎里会输的关键词组合
- 只输出查询本身，每行一个，不要编号，不要解释

用户问题：{query}"""

    data = call_chat(prompt)
    lines = [ln.strip().lstrip("0123456789.-) ") for ln in data.strip().split("\n") if ln.strip()]
    # 去掉可能残留的引号
    lines = [ln.strip('"\'') for ln in lines]
    return lines[:n] if lines else [query]


# ============ ② 多路检索（每个改写后的查询都检索） ============
def multi_query_retrieve(
    queries: list[str],
    chunks: list[str],
    vectors: list[list[float]],
    top_k: int = RECALL_K,
) -> list[int]:
    """对每个查询做「向量+BM25」混合检索，RRF 融合所有查询的结果，返回合并的文档下标排名。"""
    bm25 = BM25(chunks)
    # 收集所有查询在两个检索器下的排名
    all_vec_rank: list[int] = []
    all_bm25_rank: list[int] = []
    for q in queries:
        q_vec = embed([q])[0]
        vec_scored = sorted(
            [(cosine_similarity(q_vec, v), i) for i, v in enumerate(vectors)],
            key=lambda x: x[0], reverse=True,
        )
        all_vec_rank.extend(i for _, i in vec_scored)

        bm_scored = bm25.search(q, top_k=top_k)
        all_bm25_rank.extend(i for _, i in bm_scored)

    # 用 RRF 把所有排名融合成一个
    return rrf_fuse(all_vec_rank, all_bm25_rank, top_k=top_k)


# ============ ③ 重排序（LLM 当裁判打分） ============
def rerank(query: str, chunks: list[str], indices: list[int]) -> list[int]:
    """让 LLM 对召回的各片段打分，按相关度从高到低返回排序后的下标。"""
    # 逐条列出片段让 LLM 打分
    lines = [f"[片段{idx + 1}] {chunks[idx][:120]}..." for idx in indices]
    prompt = f"""下面是从文档库中检索到的若干片段。请评估每个片段与用户问题的相关程度，输出 0-10 的整数分（10=高度相关）。只输出"片段号: 分数"格式，每行一个。

用户问题：{query}

{chr(10).join(lines)}"""

    data = call_chat(prompt)
    # 解析 LLM 打的分：形如 "片段1: 8" 或 "片段2: 3"
    scores: dict[int, float] = {}
    for ln in data.strip().split("\n"):
        ln = ln.strip()
        if ":" not in ln:
            continue
        left, right = ln.split(":", 1)
        # 提取片段号
        import re
        m = re.search(r"(\d+)", left)
        if not m:
            continue
        idx_num = int(m.group(1))
        # 找到对应实际下标
        if 1 <= idx_num <= len(indices):
            try:
                score = float(right.strip().split()[0])
                scores[indices[idx_num - 1]] = score
            except (ValueError, IndexError):
                continue

    # 没打分的片段给默认分 0（排在后面）
    ranked = sorted(indices, key=lambda i: scores.get(i, 0), reverse=True)
    return ranked


# ============ 生成 ============
def call_chat(prompt: str) -> str:
    """调用千问对话模型。"""
    req = urllib.request.Request(
        f"{API_BASE}/chat/completions",
        data=json.dumps({
            "model": LLM_MODEL,
            "messages": [
                {"role": "system", "content": "你是一个严谨的知识库问答助手。"},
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


def generate(query: str, contexts: list[str]) -> str:
    context_block = "\n\n---\n\n".join(f"[片段{i + 1}] {c}" for i, c in enumerate(contexts))
    prompt = f"""请只根据下面的资料片段回答用户问题。如果资料中没有答案，请直接说"资料中没有相关信息"，不要编造。

资料片段：
{context_block}

用户问题：{query}"""
    return call_chat(prompt)


# ============ 主流程 ============
def main():
    if len(sys.argv) < 3:
        print("用法: python mini_rag_advanced.py <文档路径> <问题>")
        sys.exit(1)
    doc_path, query = sys.argv[1], " ".join(sys.argv[2:])
    if not DASHSCOPE_API_KEY:
        print("❌ 请先设置 DASHSCOPE_API_KEY 环境变量。")
        sys.exit(1)

    text = read_document(doc_path)
    chunks = chunk_text(text)
    vectors = embed(chunks)

    print("=" * 66)
    print("  查询改写 + 重排序 演示")
    print("=" * 66)

    print(f"\n① 原始问题: {query}")

    print("\n② 查询改写（LLM 生成多个查询，带文档主题）：")
    queries = rewrite_query(query, chunks, n=3)
    for i, q in enumerate(queries):
        print(f"   查询{i + 1}: {q}")

    print(f"\n③ 多路混合检索（召回 top-{RECALL_K}）：")
    recalled = multi_query_retrieve(queries, chunks, vectors, top_k=RECALL_K)
    print(f"   召回 {len(recalled)} 段:", [i + 1 for i in recalled])
    for i in recalled:
        print(f"     段{i + 1}: {chunks[i][:40]}...")

    print(f"\n④ LLM 重排序（精排取 top-{TOP_K}）：")
    ranked = rerank(query, chunks, recalled)
    final = ranked[:TOP_K]
    print(f"   精排结果:", [i + 1 for i in final])

    print("\n" + "=" * 66)
    print("🧐 对比：")
    print("   普通 RAG 直接拿原问题检索 top-3")
    print("   进阶 RAG 先改写多查询 → 多路召回 top-6 → 重排序精排 top-3")
    print("=" * 66)

    print("\n📝 基于精排片段生成回答：\n")
    answer = generate(query, [chunks[i] for i in final])
    print(answer)


if __name__ == "__main__":
    main()
