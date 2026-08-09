# -*- coding: utf-8 -*-
"""
agent_langchain2.py —— LangChain 1.x 多工具 Agent（create_agent 新版 API）
================================================
适配 LangChain 1.3.x 的 create_agent API。

用法：
  python agent_langchain2.py "番茄炒蛋用几个鸡蛋？每个50克，一共多少克？"
"""

import os
import re
import sys
from datetime import datetime

from langchain_core.tools import tool
from langchain_openai import ChatOpenAI

DASHSCOPE_API_KEY = os.environ.get("DASHSCOPE_API_KEY", "")
LLM_MODEL = "qwen-plus"
API_BASE = "https://dashscope.aliyuncs.com/compatible-mode/v1"


@tool
def search_kb(query: str) -> str:
    """在企业知识库中检索与问题相关的资料片段。当问题涉及具体文档内容时使用。"""
    kb = {
        "年假": "年假：入职满1年5天，满3年10天，满5年15天",
        "报销": "报销流程：OA系统提交，上级审批，财务审核，5个工作日到账",
        "差旅": "差旅住宿：一线城市每晚不超过500元，其他城市350元",
        "番茄炒蛋": "番茄炒蛋食材：番茄2个、鸡蛋3个、小葱1根、盐、糖、食用油",
        "鸡蛋": "鸡蛋：每个约50克，热量约70大卡",
        "食用油": "食用油：每汤匙约14克，热量约120大卡",
    }
    for key, value in kb.items():
        if key in query:
            return value
    return "知识库中没有找到相关内容"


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

    system_prompt = """你是一个智能助手，可以调用工具来回答问题。

可用工具：
- search_kb: 查询企业知识库
- calculator: 数学计算
- current_time: 查时间

思考过程：如果问题需要多个步骤，一步步来。比如：
  1. 先用 search_kb 查资料
  2. 再用 calculator 计算结果
  3. 综合给出答案
"""

    # LangChain 1.x: create_agent 返回 CompiledStateGraph
    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=system_prompt,
    )
    return agent


def main():
    if len(sys.argv) < 2:
        print("用法: python agent_langchain2.py \"问题\"")
        sys.exit(1)
    question = " ".join(sys.argv[1:])
    agent = build_agent()
    print(f"\n🤖 用户: {question}\n")
    # create_agent 的 invoke 接收 dict
    result = agent.invoke({"messages": [("user", question)]})
    # 提取最终输出
    messages = result.get("messages", [])
    if messages:
        last = messages[-1]
        # 取 assistant 的 content
        if hasattr(last, "content"):
            print("\n📝 最终回答:")
            print(last.content)
        else:
            print("\n📝 结果:", messages)
    else:
        print("⚠️ 没有生成回答")


if __name__ == "__main__":
    main()
