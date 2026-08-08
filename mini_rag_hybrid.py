# -*- coding: utf-8 -*-
"""
mini_rag_hybrid.py —— 混合检索（向量 + BM25 + RRF）
================================================
给纯向量检索加上第二条腿：BM25 关键词检索，再用 RRF 融合。

为什么需要两条腿？
  - 向量检索（语义）：擅长「意思相近但字面不同」
      例：搜「如何让模型不胡说」→ 能匹配「降低幻觉」
  - BM25（关键词）：擅长「精确词命中」
      例：搜「RFC 8252」→ 能匹配含「RFC 8252」的片段
  - RRF 融合：把两个检索器的排名合并，取两者之长

用法：
  python mini_rag_hybrid.py doc.txt "你的问题"
"""

import os
import sys
import math
import json
import urllib.request
import re
from collections import Counter

# 复用 mini_rag 的配置与函数
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mini_rag import (
    DASHSCOPE_API_KEY, LLM_MODEL, EMBED_MODEL, API_BASE, TOP_K,
    read_document, chunk_text, embed, cosine_similarity,
)


# ==================== 手写 BM25 ====================
class BM25:
    """最小可用的 BM25 实现（约 30 行核心）。"""

    def __init__(self, corpus: list[str], k1: float = 1.5, b: float = 0.75):
        self.corpus = corpus
        self.k1 = k1
        self.b = b
        self.N = len(corpus)                     # 总文档数
        self.doc_lens = [len(self._tokenize(d)) for d in corpus]      # 每篇词数
        self.avg_len = sum(self.doc_lens) / self.N if self.N else 0   # 平均词数
        # 统计每个词出现在几篇文档里（用于 IDF）
        self.df: Counter = Counter()
        for d in corpus:
            self.df.update(set(self._tokenize(d)))
        self.idf_cache: dict[str, float] = {}

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """极简中文分词：按 2-gram 切（真实项目用 jieba）。"""
        text = re.sub(r"\s+", "", text)
        if len(text) <= 1:
            return list(text)
        return [text[i:i + 2] for i in range(len(text) - 1)]

    def _idf(self, term: str) -> float:
        """稀有词权重：log(1 + (N - n + 0.5) / (n + 0.5))，n=含词文档数。"""
        if term in self.idf_cache:
            return self.idf_cache[term]
        n = self.df.get(term, 0)
        idf = math.log(1 + (self.N - n + 0.5) / (n + 0.5))
        self.idf_cache[term] = idf
        return idf

    def score(self, query: str, doc_idx: int) -> float:
        """给第 doc_idx 篇文档针对 query 打 BM25 分。"""
        tf = Counter(self._tokenize(self.corpus[doc_idx]))
        doc_len = self.doc_lens[doc_idx]
        total = 0.0
        for term in set(self._tokenize(query)):
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            # BM25 词频饱和公式
            num = freq * (self.k1 + 1)
            denom = freq + self.k1 * (1 - self.b + self.b * doc_len / self.avg_len)
            total += self._idf(term) * num / denom
        return total

    def search(self, query: str, top_k: int = 3) -> list[tuple[float, int]]:
        """返回 [(分数, 文档下标), ...] 按分降序。"""
        scored = [(self.score(query, i), i) for i in range(self.N)]
        scored.sort(key=lambda x: x[0], reverse=True)
        return [s for s in scored if s[0] > 0][:top_k]


# ==================== RRF 融合 ====================
def rrf_fuse(vector_rank: list[int], bm25_rank: list[int], top_k: int = TOP_K, k: int = 60) -> list[int]:
    """Reciprocal Rank Fusion：把两个检索器的文档排名融合。

    vector_rank / bm25_rank: 文档下标列表，按「排名从好到差」排列。
    每个文档在某个检索器里排名 r，贡献分 1/(k + r)。
    k=60 是经验值，让融合对排名差异不那么敏感。
    """
    scores: dict[int, float] = {}
    for rank_list in (vector_rank, bm25_rank):
        for rank, doc_idx in enumerate(rank_list):     # rank 从 0 开始
            scores[doc_idx] = scores.get(doc_idx, 0.0) + 1.0 / (k + rank + 1)
    # 按融合分降序，取前 top_k
    return [idx for idx, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)][:top_k]


# ==================== 混合检索主流程 ====================
def hybrid_retrieve(
    query: str,
    chunks: list[str],
    vectors: list[list[float]],
    top_k: int = TOP_K,
) -> tuple[list[tuple[float, int, str]], list[int], list[int]]:
    """双路检索 + RRF 融合。

    返回 (融合结果, 向量路排名, BM25路排名)，
    融合结果元素为 (融合分, 文档下标, 片段文本)。
    """
    # 腿 1：向量检索（语义）
    q_vec = embed([query])[0]
    vec_scores = [(cosine_similarity(q_vec, v), i) for i, v in enumerate(vectors)]
    vec_scores.sort(key=lambda x: x[0], reverse=True)
    vector_rank = [i for _, i in vec_scores]           # 向量路排名

    # 腿 2：BM25 检索（关键词）
    bm25 = BM25(chunks)
    bm25_results = bm25.search(query, top_k=top_k)
    bm25_rank = [i for _, i in bm25_results]           # BM25 路排名

    # 融合
    fused_idx = rrf_fuse(vector_rank, bm25_rank, top_k=top_k)

    # 算融合分用于展示
    fused_results = []
    for idx in fused_idx:
        vec_score = cosine_similarity(q_vec, vectors[idx])
        bm25_score = bm25.score(query, idx)
        fused_results.append((vec_score + bm25_score, idx, chunks[idx]))
    return fused_results, vector_rank, bm25_rank


# ==================== 生成 ====================
def generate(query: str, contexts: list[str]) -> str:
    context_block = "\n\n---\n\n".join(
        f"[片段{i + 1}] {c}" for i, c in enumerate(contexts)
    )
    prompt = f"""请只根据下面的资料片段回答用户问题。如果资料中没有答案，请直接说"资料中没有相关信息"，不要编造。

资料片段：
{context_block}

用户问题：{query}"""
    req = urllib.request.Request(
        f"{API_BASE}/chat/completions",
        data=json.dumps({
            "model": LLM_MODEL,
            "messages": [
                {"role": "system", "content": "你是一个严谨的知识库问答助手，只依据给定资料回答。"},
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


# ==================== 主流程 ====================
def main():
    if len(sys.argv) < 3:
        print("用法: python mini_rag_hybrid.py <文档路径> <问题>")
        sys.exit(1)
    doc_path, query = sys.argv[1], " ".join(sys.argv[2:])
    if not DASHSCOPE_API_KEY:
        print("❌ 请先设置 DASHSCOPE_API_KEY 环境变量。")
        sys.exit(1)

    text = read_document(doc_path)
    chunks = chunk_text(text)
    vectors = embed(chunks)

    print("=" * 66)
    print("  混合检索演示")
    print("=" * 66)
    print(f"  文档切成 {len(chunks)} 段\n")

    # 单腿：纯向量
    q_vec = embed([query])[0]
    vec_only = sorted(
        [(cosine_similarity(q_vec, v), i) for i, v in enumerate(vectors)],
        key=lambda x: x[0], reverse=True,
    )
    print("🔍 纯向量检索（只有一条腿）：")
    for score, i in vec_only[:TOP_K]:
        print(f"   段{i + 1}  相似度 {score:.3f}  {chunks[i][:30]}...")

    print("\n🔍 BM25 关键词检索（第二条腿）：")
    bm25 = BM25(chunks)
    for score, i in bm25.search(query, top_k=TOP_K):
        print(f"   段{i + 1}  BM25 {score:.3f}  {chunks[i][:30]}...")

    # 双腿：RRF 融合
    fused, vec_rank, bm25_rank = hybrid_retrieve(query, chunks, vectors, top_k=TOP_K)
    print("\n🔀 RRF 融合（两条腿合并）：")
    print(f"   向量路排名: {[i + 1 for i in vec_rank]}")
    print(f"   BM25路排名: {[i + 1 for i in bm25_rank]}")
    for score, i, c in fused:
        print(f"   段{i + 1}  融合分 {score:.3f}  {c[:30]}...")

    print("\n" + "=" * 66)
    print("🧐 观察：两种检索选中的段落可能不一样，")
    print("   融合后的结果综合了两边。去你的 doc.txt 里核对一下吧。")
    print("=" * 66)

    print("\n📝 基于融合结果生成回答：\n")
    answer = generate(query, [c for _, _, c in fused])
    print(answer)


if __name__ == "__main__":
    main()
