# -*- coding: utf-8 -*-
"""
agent_langchain.py —— 基于 LangChain 的多工具 Agent
================================================
一个能自主选择工具的 Agent，核心价值：多步推理。

工具：
  - search_kb: RAG 知识库检索（复用你的手写检索思路）
  - calculator: 数学计算（Python 求值，白名单）
  - current_time: 查当前时间

示例问题：
  "番茄炒蛋的食材里鸡蛋有几个？"     → 走 search_kb
  "3个鸡蛋 + 2个番茄一共多少食材？"  → 走 calculator
  "现在几点了？"                    → 走 current_time
  "先查番茄炒蛋用几个鸡蛋，再算出 3 个鸡蛋的重量（每个约 50g）" → 多步：search + calculate

用法（本地，venv 激活）：
  python agent_langchain.py "你的问题"

技术栈：LangChain + 千问（qwen-plus）
"""

import os
import re
import sys
from datetime import datetime

from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

# ============ 配置 ============
DASHSCOPE_API_KEY = os.environ.get("DASHSCOPE_API_KEY", "")
LLM_MODEL = "qwen-plus"
API_BASE = "https://dashscope.aliyuncs.com/compatible-mode/v1"


# ============ 工具 1：知识库检索（RAG） ============
@tool
def search_kb(query: str) -> str:
    """在企业知识库中检索与问题相关的资料片段。当问题涉及具体文档内容时使用。"""
    # 这里用最简单的模拟：一个小的内置知识库
    # 实际可以换成你的 mini_rag 或 DeepTutor RAG
    kb = {
        "年假": "年假：入职满1年5天，满3年10天，满5年15天",
        "报销": "报销流程：OA系统提交，上级审批，财务审核，5个工作日到账",
        "差旅": "差旅住宿：一线城市每晚不超过500元，其他城市350元",
        "番茄炒蛋": "番茄炒蛋食材：番茄2个、鸡蛋3个、小葱1根、盐、糖、食用油",
        "鸡蛋": "鸡蛋：每个约50克，热量约70大卡",
        "食用油": "食用油：每汤匙约14克，热量约120大卡",
    }
    # 简单关键词匹配（演示用，真实可换向量检索）
    for key, value in kb.items():
        if key in query:
            return value
    return "知识库中没有找到相关内容"


# ============ 工具 2：计算器（白名单） ============
@tool
def calculator(expression: str) -> str:
    """计算数学表达式。传入纯数学表达式，如 '3 * 50' 或 '3 * 70 + 2 * 120'。"""
    # 安全检查：只允许数字、运算符、括号
    if not re.match(r"^[0-9+\-*/().\s]+$", expression):
        return "表达式包含非法字符"
    try:
        result = eval(expression, {"__builtins__": {}}, {})
        return f"{expression} = {result}"
    except Exception as e:
        return f"计算失败: {e}"


# ============ 工具 3：当前时间 ============
@tool
def current_time() -> str:
    """返回当前的日期和时间。"""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


# ============ 构建 Agent ============
def build_agent():
    if not DASHSCOPE_API_KEY:
        print("请先设置 DASHSCOPE_API_KEY 环境变量")
        sys.exit(1)

    # LLM：千问（OpenAI 兼容端点）
    llm = ChatOpenAI(
        model=LLM_MODEL,
        api_key=DASHSCOPE_API_KEY,
        base_url=API_BASE,
        temperature=0,
    )

    # 用 LangChain 的 Agent（工具选择循环）
    # LangChain 1.x 推荐用 create_agent + AgentExecutor
    from langchain.agents import AgentExecutor, create_react_agent
    from langchain_core.prompts import PromptTemplate

    tools = [search_kb, calculator, current_time]

    prompt = PromptTemplate.from_template(
        """你是一个智能助手，可以调用工具来回答问题。

可用工具：
- search_kb: 查询企业知识库
- calculator: 数学计算
- current_time: 查时间

思考过程：如果一个问题需要多个步骤，一步步来。比如：
  1. 先用 search_kb 查资料
  2. 再用 calculator 计算结果
  3. 综合给出答案

工具名和参数必须在 Action 中给出，格式：
Question: {input}
Thought: 你的思考
Action: 工具名
Action Input: 工具参数
Observation: 工具结果
...（重复）
Thought: 我已经有足够信息回答
Final Answer: 最终答案

{agent_scratchpad}"""
    )

    agent = create_react_agent(llm=llm, tools=tools, prompt=prompt)
    executor = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        handle_parsing_errors=True,
        max_iterations=5,
    )
    return executor


def main():
    if len(sys.argv) < 2:
        print("用法: python agent_langchain.py \"问题\"")
        sys.exit(1)
    question = " ".join(sys.argv[1:])
    executor = build_agent()
    print(f"\n🤖 用户: {question}\n")
    result = executor.invoke({"input": question})
    print("\n" + "=" * 60)
    print("📝 最终回答:")
    print(result["output"])
    print("=" * 60)


if __name__ == "__main__":
    main()
