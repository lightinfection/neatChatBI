"""联网搜索工具 - 使用 Tavily 或其他搜索引擎进行联网查询"""

from langchain_core.tools import tool
from langchain_community.tools.tavily_search import TavilySearchResults
import os
from dotenv import load_dotenv
from typing import Optional

load_dotenv()


def _get_search_tool():
    """获取搜索工具实例"""
    tavily_api_key = os.getenv("TAVILY_API_KEY")
    if tavily_api_key:
        return TavilySearchResults(
            max_results=5,
            api_key=tavily_api_key,
        )
    else:
        # 如果没有配置 Tavily，返回一个简单的工具
        return None


@tool
def web_search(query: str) -> dict:
    """
    使用联网搜索工具查询信息。
    
    Args:
        query: 搜索查询字符串
        
    Returns:
        包含搜索结果的字典：
        - success: 是否成功
        - results: 搜索结果列表
        - error: 如果有错误，错误信息
    """
    search_tool = _get_search_tool()
    
    if search_tool is None:
        # 如果没有配置搜索工具，返回提示信息
        return {
            "success": False,
            "results": [],
            "error": "未配置 TAVILY_API_KEY，无法进行联网搜索。请在 .env 文件中配置。",
        }
    
    try:
        results = search_tool.invoke(query)
        
        # 格式化结果
        formatted_results = []
        if isinstance(results, list):
            for result in results:
                if isinstance(result, dict):
                    formatted_results.append({
                        "title": result.get("title", ""),
                        "url": result.get("url", ""),
                        "content": result.get("content", ""),
                    })
        
        return {
            "success": True,
            "results": formatted_results,
            "error": None,
        }
    except Exception as e:
        return {
            "success": False,
            "results": [],
            "error": f"搜索时出错: {str(e)}",
        }


# 导出工具实例
web_search_tool = web_search
