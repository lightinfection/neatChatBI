"""联网搜索工具 - 使用 DuckDuckGo 进行联网查询"""

from langchain_core.tools import tool
from langchain_community.tools.ddg_search.tool import DuckDuckGoSearchResults
import os
from dotenv import load_dotenv
from typing import Optional

load_dotenv()

def _get_search_tool():
    """获取搜索工具实例"""
    return DuckDuckGoSearchResults(
        max_results=5,
    )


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
        elif isinstance(results, str):
            # DuckDuckGo 有时会返回字符串格式的结果
            return {
                "success": True,
                "results": [{"title": "搜索结果", "url": "", "content": results}],
                "error": None,
            }
        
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
