# -*- coding: utf-8 -*-
"""
mini_rag.py —— 纯手写最小 RAG（约 150 行）
================================================
用最简单的方式实现 RAG 五步闭环，不依赖任何 RAG 框架：
    1. 读文档   (read_document)
    2. 切分     (chunk_text)
    3. 向量化   (embed, 调千问 text-embedding-v4)
    4. 检索     (cosine_similarity + retrieve)
    5. 生成     (generate, 调千问 qwen-plus)

使用方法：
    1. 安装依赖：    pip install requests
    2. 配置环境变量：setx DASHSCOPE_API_KEY "你的Key"
       （或在本文件底部填 DASHSCOPE_API_KEY）
    3. 准备文档：    新建一个 doc.txt（utf-8）
    4. 运行：        python mini_rag.py doc.txt "你的问题"
示例：
    python mini_rag.py doc.txt "番茄炒蛋要放几个鸡蛋？"
"""

import os
import sys
import math
import json
import time
import urllib.request

# ============ 配置区（改这里） ============
DASHSCOPE_API_KEY = os.environ.get("DASHSCOPE_API_KEY", "")   # 你的千问 Key
LLM_MODEL = "qwen-plus"                    # 对话模型
EMBED_MODEL = "text-embedding-v4"          # 向量模型
EMBED_DIM = 1024                           # 向量维度
API_BASE = "https://dashscope.aliyuncs.com/compatible-mode/v1"
TOP_K = 3                                  # 检索返回几段
CHUNK_SIZE = 200                           # 每段多少字符
CHUNK_OVERLAP = 30
# 相邻段重叠字符数
# ==========================================


# ---------- 第 1 步：读文档 ----------
def read_document(path: str) -> str:
    """把文件内容读成一段文本。"""
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


# ---------- 第 2 步：切分 ----------
def chunk_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """把长文本切成若干小段，段与段之间留 overlap 避免切碎语义。"""
    chunks = []
    step = size - overlap
    i = 0
    while i < len(text):
        chunks.append(text[i:i + size])
        i += step
        if i >= len(text):          # 最后一段可能不足 size，但已包含尾部
            break
    return [c for c in chunks if c.strip()]


# ---------- 第 3 步：向量化 ----------
def call_api(payload: dict, max_retries: int = 5) -> dict:
    """向 DashScope OpenAI 兼容端点发请求（embed 和 chat 共用）。

    带自动重试：网络抖动/连接中断时重试（最多 max_retries 次，指数退避）。
    这是生产级 API 调用的基本要求——DeepTutor 的适配器也是这么做的。
    """
    url = f"{API_BASE}/embeddings" if "input" in payload else f"{API_BASE}/chat/completions"
    last_exc = None
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {DASHSCOPE_API_KEY}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            with urllib.request.urlopen(req) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            last_exc = exc
            wait = 2 ** attempt  # 指数退避：1s, 2s, 4s, 8s, 16s
            print(f"⚠️  API 调用失败（第{attempt + 1}次）：{type(exc).__name__}，{wait}s后重试...")
            time.sleep(wait)
    raise last_exc


def embed(texts: list[str]) -> list[list[float]]:
    """把一批文本转成向量。"""
    if not texts:
        return []
    data = call_api({
        "model": EMBED_MODEL,
        "input": texts,
    })
    # 响应结构：{"data": [{"embedding": [...], ...}, ...]}
    return [item["embedding"] for item in data["data"]]


# ---------- 第 4 步：检索 ----------
def cosine_similarity(a: list[float], b: list[float]) -> float:
    """两个向量的余弦相似度（越大越相似）。"""
    if len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def retrieve(query: str, chunks: list[str], vectors: list[list[float]], top_k: int = TOP_K) -> list[tuple[float, str]]:
    """把问题向量化，和所有段向量比相似度，返回最像的 top_k 段。"""
    q_vec = embed([query])[0]
    scored = [(cosine_similarity(q_vec, v), c) for v, c in zip(vectors, chunks)]
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[:top_k]


# ---------- 第 5 步：生成 ----------
def generate(query: str, contexts: list[str]) -> str:
    """把问题和检索到的段落拼给 LLM，让它基于段落回答。"""
    context_block = "\n\n---\n\n".join(
        f"[片段{i + 1}] {c}" for i, c in enumerate(contexts)
    )
    prompt = f"""请只根据下面的资料片段回答用户问题。如果资料中没有答案，请直接说"资料中没有相关信息"，不要编造。

资料片段：
{context_block}

用户问题：{query}"""
    data = call_api({
        "model": LLM_MODEL,
        "messages": [
            {"role": "system", "content": "你是一个严谨的知识库问答助手，只依据给定资料回答。"},
            {"role": "user", "content": prompt},
        ],
    })
    return data["choices"][0]["message"]["content"]


# ---------- 主流程 ----------
def main():
    if len(sys.argv) < 3:
        print("用法: python mini_rag.py <文档路径> <问题>")
        sys.exit(1)
    doc_path, query = sys.argv[1], " ".join(sys.argv[2:])
    if not DASHSCOPE_API_KEY:
        print("❌ 请先设置 DASHSCOPE_API_KEY 环境变量，或在本文件顶部填上你的 Key。")
        sys.exit(1)

    print("① 读取文档...")
    text = read_document(doc_path)
    print(f"   文档共 {len(text)} 字符")

    print("② 切分文本...")
    chunks = chunk_text(text)
    print(f"   切成 {len(chunks)} 段（每段 {CHUNK_SIZE} 字符，重叠 {CHUNK_OVERLAP}）")

    print("③ 向量化（调千问 Embedding）...")
    vectors = embed(chunks)
    print(f"   完成 {len(vectors)} 段向量（维度 {len(vectors[0]) if vectors else '?'}）")

    print(f"④ 检索（问题向量化 + 余弦相似度，top-{TOP_K}）...")
    results = retrieve(query, chunks, vectors)
    for score, c in results:
        print(f"   相似度 {score:.3f} | {c[:40]}...")

    print("⑤ 生成回答（调千问 LLM）...")
    answer = generate(query, [c for _, c in results])
    print("\n" + "=" * 60)
    print("📌 检索到的片段：")
    for i, (score, c) in enumerate(results):
        print(f"\n[{i + 1}] 相似度 {score:.3f}\n{c}")
    print("\n📝 回答：")
    print(answer)
    print("=" * 60)


if __name__ == "__main__":
    main()
