"""意图识别工具 - 分析用户输入的自然语言意图"""

from typing import Literal, TypedDict
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
import os
from dotenv import load_dotenv

load_dotenv()


class IntentAnalysis(TypedDict):
    """意图分析结果"""
    intent_type: Literal["database_query", "data_visualization", "web_search", "general_chat", "rag_retrieve"]
    requires_sql: bool
    requires_visualization: bool
    requires_web_search: bool
    requires_rag: bool
    confidence: float
    summary: str


def _get_llm():
    """获取 LLM 实例"""
    # 优先使用 OpenAI
    if os.getenv("OPENAI_API_KEY"):
        return ChatOpenAI(
            model=os.getenv("OPENAI_MODEL"),
            temperature=0,
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("OPENAI_BASE_URL"),
        )
    else:
        raise ValueError("请配置 OPENAI_API_KEY")


@tool
def analyze_intent(user_query: str) -> dict:
    """
    分析用户输入的自然语言意图，判断需要执行哪些操作。
    
    Args:
        user_query: 用户的自然语言查询
        
    Returns:
        包含意图分析结果的字典，包括：
        - intent_type: 意图类型（database_query, data_visualization, web_search, general_chat）
        - requires_rag: 是否需要RAG知识库检索
        - requires_sql: 是否需要生成和执行 SQL
        - requires_visualization: 是否需要数据可视化
        - requires_web_search: 是否需要联网搜索
        - confidence: 置信度（0-1）
        - summary: 意图摘要
    """
    llm = _get_llm()
    
    prompt = f"""分析以下用户查询的意图，并返回 JSON 格式的分析结果。

用户查询：{user_query}

请分析：
1. 用户是否想要从知识库检索信息（rag_retrieve）
2.用户是否想要查询数据库（database_query）
3. 用户是否要求数据可视化（data_visualization）
4. 用户是否在询问与数据库无关的一般性问题（web_search）
5. 用户是否只是普通聊天（general_chat）

返回格式（JSON）：
{{
    "intent_type": "database_query" | "data_visualization" | "web_search" | "general_chat",
    "requires_sql": true/false,
    "requires_visualization": true/false,
    "requires_web_search": true/false,
    "requires_rag": true/false,
    "confidence": 0.0-1.0,
    "summary": "意图摘要"
}}

规则说明：
- rag_retrieve 适用于用户询问需要参考知识库文档的场景（如产品使用方法、业务规则、历史问答等）
- 如果用户问题同时符合 rag_retrieve 和 web_search，优先标记为 rag_retrieve
- 如果用户问题同时涉及数据库查询和 RAG 检索，intent_type 标记为 database_query，但 requires_rag 设为 true
- requires_sql 仅在 intent_type 为 database_query 时为 true

只返回 JSON，不要其他内容。"""

    try:
        response = llm.invoke(prompt)
        content = response.content.strip()
        
        # 提取 JSON（处理可能的 markdown 代码块）
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0].strip()
        elif "```" in content:
            content = content.split("```")[1].split("```")[0].strip()
        
        import json
        result = json.loads(content)
        
        # 验证和标准化结果
        intent_type = result.get("intent_type", "general_chat")
        if intent_type not in ["database_query", "data_visualization", "web_search", "general_chat", "rag_retrieve"]:
            intent_type = "general_chat"
        
        return {
            "intent_type": intent_type,
            "requires_rag": result.get("requires_rag", False),
            "requires_sql": result.get("requires_sql", False),
            "requires_visualization": result.get("requires_visualization", False),
            "requires_web_search": result.get("requires_web_search", False),
            "confidence": float(result.get("confidence", 0.5)),
            "summary": result.get("summary", "未识别的意图"),
        }
    except Exception as e:
        # 如果 LLM 调用失败，使用简单的关键词匹配作为后备
        query_lower = user_query.lower()
        # 新增：RAG 相关关键词匹配
        requires_rag = any(keyword in query_lower for keyword in
                           ["文档", "手册", "规则", "产品说明", "业务流程", "历史问答", "知识库", "使用方法", "是什么", "是怎样的"])
        requires_sql = any(keyword in query_lower for keyword in ["查询", "数据", "统计", "多少", "哪些", "select", "query", "count", "sum"])
        requires_visualization = any(keyword in query_lower for keyword in ["图表", "可视化", "柱状图", "折线图", "饼图", "chart", "graph", "plot", "可视化"])

        return {
            "intent_type": "database_query" if requires_sql else "web_search",
            "requires_rag": requires_rag,
            "requires_sql": requires_sql,
            "requires_visualization": requires_visualization,
            "requires_web_search": not requires_sql and not requires_rag,
            "confidence": 0.6,
            "summary": "基于关键词的简单意图识别",
        }


# 导出工具实例
intent_analyzer_tool = analyze_intent
