# -*- coding: utf-8 -*-
"""
eval_rag.py —— 评估 RAG 检索效果（Recall@k / Hit Rate / MRR）
================================================
量化你的检索到底好不好。用一个小测试集：
每个问题标注「正确答案应该出现在哪一段」，然后看检索是否把它找出来。

三个指标（面试必会解释）：
  - Hit Rate@k：top-k 结果里是否包含正确答案（有问题命中则算中）
  - Recall@k：  正确答案段落在 top-k 里被找到的比例（每段分别算）
  - MRR：       第一个正确答案在结果里的排名倒数（越靠前越大）

用法：
  1. 在测试集里填你的问题 + 期望命中的片段号
  2. python eval_rag.py
"""

import os
import sys
import math
import json
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mini_rag import (
    DASHSCOPE_API_KEY, EMBED_MODEL, API_BASE,
    read_document, chunk_text, embed, cosine_similarity,
)
from mini_rag_hybrid import BM25, rrf_fuse

# ============ 配置 ============
DOC_PATH = "doc.txt"
TOP_K = 3
# ============================


# ---------- 测试集：手填 ----------
# 每个条目: {"query": 问题, "relevant": [期望命中的片段下标（从0开始）]}
# 下标对应 chunk_text 切出来的段落顺序。先跑一次打印所有片段，
# 再根据内容把相关片段填进去。
TEST_SET = [
    {"query": "番茄炒蛋要放几个鸡蛋？", "relevant": [1]},
    {"query": "为什么要加白醋？", "relevant": [1]},
    {"query": "番茄要不要去皮？", "relevant": [0]},
    {"query": "最后要撒什么？", "relevant": [2]},
    {"query": "番茄太酸怎么办？", "relevant": [2]},
    {"query": "怎么让鸡蛋更蓬松？", "relevant": [1]},
]


# ---------- 指标计算 ----------
def hit_rate_at_k(ranked_list, relevant_set, k):
    """top-k 里有没有命中相关片段？"""
    top_k = set(ranked_list[:k])
    return 1.0 if top_k & relevant_set else 0.0


def recall_at_k(ranked_list, relevant_set, k):
    """top-k 里命中了多少个相关片段 / 总共多少个相关片段。"""
    if not relevant_set:
        return 0.0
    top_k = set(ranked_list[:k])
    return len(top_k & relevant_set) / len(relevant_set)


def mrr(ranked_list, relevant_set):
    """第一个相关片段在结果中的排名倒数。"""
    for rank, idx in enumerate(ranked_list):
        if idx in relevant_set:
            return 1.0 / (rank + 1)
    return 0.0


# ---------- 两种检索模式 ----------
def retrieve_vector(query, chunks, vectors, top_k):
    """纯向量检索。"""
    q_vec = embed([query])[0]
    scored = sorted(
        [(cosine_similarity(q_vec, v), i) for i, v in enumerate(vectors)],
        key=lambda x: x[0], reverse=True,
    )
    return [i for _, i in scored[:top_k]]


def retrieve_hybrid(query, chunks, vectors, top_k):
    """向量+BM25 混合检索（RRF 融合）。"""
    q_vec = embed([query])[0]
    vec_rank = sorted(
        [(cosine_similarity(q_vec, v), i) for i, v in enumerate(vectors)],
        key=lambda x: x[0], reverse=True,
    )
    vector_rank = [i for _, i in vec_rank]

    bm25 = BM25(chunks)
    bm25_rank = [i for _, i in bm25.search(query, top_k=len(chunks))]

    return rrf_fuse(vector_rank, bm25_rank, top_k=top_k)


# ---------- 主流程 ----------
def main():
    if not DASHSCOPE_API_KEY:
        print("❌ 请先设置 DASHSCOPE_API_KEY 环境变量。")
        sys.exit(1)

    text = read_document(DOC_PATH)
    chunks = chunk_text(text)
    vectors = embed(chunks)
    print(f"📄 文档切成 {len(chunks)} 段：\n")
    for i, c in enumerate(chunks):
        print(f"  [{i}] {c[:50]}...")
    print("\n" + "=" * 66)

    for mode, fn in [("纯向量", retrieve_vector), ("混合检索", retrieve_hybrid)]:
        hit_total = 0
        recall_sum = 0.0
        mrr_sum = 0.0
        n = len(TEST_SET)

        for item in TEST_SET:
            q = item["query"]
            rel = set(item["relevant"])
            ranked = fn(q, chunks, vectors, TOP_K)
            hit_total += hit_rate_at_k(ranked, rel, TOP_K)
            recall_sum += recall_at_k(ranked, rel, TOP_K)
            mrr_sum += mrr(ranked, rel)

        print(f"\n📊 {mode}（top-{TOP_K}）在 {n} 个问题上：")
        print(f"   Hit Rate@{TOP_K}: {hit_total / n:.2f}  （{hit_total}/{n} 个问题命中）")
        print(f"   Recall@{TOP_K}:   {recall_sum / n:.3f}")
        print(f"   MRR:            {mrr_sum / n:.3f}")

    print("\n" + "=" * 66)
    print("🧐 解释：")
    print("   Hit Rate 高 = 大多数问题能在 top-k 里找到答案")
    print("   Recall 高  = 相关片段被找得全")
    print("   MRR 高      = 答案排得靠前")
    print("   对比两种模式的指标，就能量化混合检索的提升。")


if __name__ == "__main__":
    main()
