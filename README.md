# DeepTutor RAG 学习与实践

> 从零手写 RAG 全链路 + 基于 DeepTutor 的二次开发 + LangChain Agent 进阶

这是一个 **RAG（检索增强生成）学习与实战项目**。我从零手写了完整的最小 RAG 系统（不依赖任何 RAG 框架），深入理解了 RAG 的每一步；基于港大开源项目 [DeepTutor](https://github.com/HKUDS/DeepTutor)（31k+ star）做了二次开发；并进一步用 **LangChain 搭建了多工具 Agent**，实现了「检索 → 计算」的多步推理。

---

## 目录

- [一、核心能力](#一核心能力)
- [二、手写 RAG 脚本（10 个）](#二手写-rag-脚本10-个)
- [三、LangChain Agent + RAG 集成](#三langchain-agent--rag-集成)
- [四、幻觉处理的四层防线](#四幻觉处理的四层防线)
- [五、基于 DeepTutor 的二次开发](#五基于-deeptutor-的二次开发)
- [六、关键认知](#六关键认知)
- [七、快速开始](#七快速开始)

---

## 一、核心能力

| 能力 | 说明 | 对应脚本/文件 |
|---|---|---|
| RAG 五步闭环 | 读文档、切分、向量化、检索、生成 | `mini_rag.py` |
| 混合检索 | 向量 + BM25 + RRF 融合 | `mini_rag_hybrid.py` |
| 查询改写 | LLM 生成多查询扩大召回 | `mini_rag_advanced.py` |
| 重排序 | 召回多、精排准 | `mini_rag_advanced.py` |
| Function Calling | 模型自主决定是否检索 | `agent_rag.py` |
| **LangChain Agent** | **多工具 Agent + RAG 集成** | `agent_langchain_rag.py` |
| FastAPI 服务化 | RAG 封装成 HTTP 服务 | `rag_server.py` |
| RAG 评估 | Recall@k / Hit Rate / MRR | `eval_rag.py` |

## 二、手写 RAG 脚本（10 个）

| 脚本 | 功能 | 亮点 |
|---|---|---|
| `mini_rag.py` | 最小 RAG（约 170 行） | 五步闭环，含 API 自动重试 |
| `mini_rag_hybrid.py` | 混合检索（向量+BM25+RRF） | 手写 BM25 + RRF 融合 |
| `mini_rag_advanced.py` | 查询改写 + 重排序 | 多路召回 + LLM 精排 |
| `mini_rag_advanced2.py` | 改写带文档主题 | 解决改写跑偏 |
| `mini_rag_cited.py` | 引用溯源 | 答案标注来源片段 |
| `hallucination_demo.py` | 幻觉对比实验 | 严格 vs 放飞 prompt |
| `agent_rag.py` | Function Calling 版 RAG | 模型自主决定是否检索 |
| `rag_server.py` | FastAPI 服务化 | RAG 封装成 HTTP API |
| `eval_rag.py` | RAG 效果评估 | Recall@k / Hit Rate / MRR |
| `audit_demo.py` | 企业审计追溯 | 谁/时间/访问了什么 |

## 三、LangChain Agent + RAG 集成

这是进阶部分——用 LangChain 搭一个多工具 Agent，并把**手写 RAG 作为工具**集成进去。

**工具集：**
- `search_kb`: 手写 RAG（向量检索知识库）
- `calculator`: 数学计算
- `current_time`: 查时间

**核心价值：多步推理。** 例如问「番茄炒蛋用几个鸡蛋？每个鸡蛋50克，一共多少克？」：
1. Agent 先调 `search_kb` 检索 → 得到「鸡蛋3个」
2. 再调 `calculator` 计算 → 3 × 50 = 150
3. 综合回答「150克」

**实测输出：**
```
用户: 番茄炒蛋用几个鸡蛋？每个鸡蛋50克，一共多少克？
Agent 检索 → 根据知识库内容，番茄炒蛋通常使用三个鸡蛋
Agent 计算 → 3 × 50 = 150 克
最终回答: 三个鸡蛋，一共150克
```

**技术要点：**
- LangChain 1.x 使用 `create_agent` 新版 API（不是老的 `create_react_agent`）
- `@tool` 装饰器把普通函数变成 Agent 可调用的工具
- 通过 system prompt 约束「涉及事实必须先检索」，避免模型凭常识回答

## 四、幻觉处理的四层防线

| 防线 | 方法 | 实证 |
|---|---|---|
| 1. prompt 约束 | 只依据资料回答 | 放飞模式编出「450 千卡」 |
| 2. 引用溯源 | 答案标注来源片段 | 编造内容标不出来源 |
| 3. 检索置信度 | 低置信度红色警告 | 裁员赔偿 0.415 触发警告 |
| 4. 生成层强约束 | 低置信度阻断编造 | 模型拒答而非编造 |

## 五、基于 DeepTutor 的二次开发

> DeepTutor 是港大开源项目，本仓库不包含其源码，只记录我的二次开发学习成果。原项目：[HKUDS/DeepTutor](https://github.com/HKUDS/DeepTutor)

### 检索置信度功能（核心亮点）

给 DeepTutor 增加原版没有的「检索置信度评估」：

- **后端**：检索后计算 top-k 片段平均相似度作为置信度，低于阈值标记 `should_decline`
- **前端**：低置信度时回答气泡顶部渲染红色警告
- **调试发现**：混合检索的 RRF 融合分（`1/(k+rank)`）不是相似度，切纯向量检索才拿到正确分数

### 企业级改造

- **多用户权限隔离**：用 grant 机制给不同用户分配知识库和模型，实测员工看不到财务敏感库
- **审计追溯**：每次知识库访问记录到 `usage.jsonl`，谁/时间/访问了什么全程可查
- **场景化人设**：改 system prompt 为企业知识库助手

## 六、关键认知

1. **RRF 融合分 ≠ 相似度**——混合检索返回的 `node.score` 是 `1/(k+rank)`，量纲极小，不能当置信度
2. **置信度 ≠ 知识库有没有答案**——置信度反映「检索质量」，`裁员`（真没有）和`年假`（有但没召回）分数可能一样
3. **检索和生成是解耦的**——检索再准，生成面对模糊问题仍可能误拒或误答
4. **防幻觉是系统性工程**——从 prompt 到溯源到置信度到生成层，四层防线层层递进
5. **Agent 多步推理**——LangChain Agent 能「先检索再计算」，这是它区别于普通 RAG 的核心

## 七、快速开始

```bash
# 安装依赖
pip install requests
pip install langchain langchain-openai langchain-core

# 设置千问 API Key
export DASHSCOPE_API_KEY="你的Key"

# 跑最小 RAG
python mini_rag.py doc.txt "番茄炒蛋要放几个鸡蛋？"

# 混合检索
python mini_rag_hybrid.py doc.txt "爽口"

# 幻觉对比实验
python hallucination_demo.py doc.txt "这道菜的热量是多少？"

# LangChain Agent + RAG（多步推理）
python agent_langchain_rag.py "番茄炒蛋用几个鸡蛋？每个鸡蛋50克，一共多少克？"
```

---

**技术栈**：Python · 千问大模型（qwen-plus / text-embedding-v4）· 向量检索 · BM25 · RRF · LangChain · FastAPI

**联系方式**：[黄毅鑫](mailto:cman33421990@gmail.com) · 求职方向：RAG / 大模型应用开发
