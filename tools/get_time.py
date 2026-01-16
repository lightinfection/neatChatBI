"""获取当前时间工具"""

from datetime import datetime
from langchain_core.tools import tool


@tool
def get_current_time() -> dict:
    """
    获取当前本地时间。
    
    Returns:
        包含当前时间的字典：
        - success: 是否成功
        - datetime: 当前日期时间字符串 (ISO 格式)
        - formatted: 格式化的日期时间字符串
        - timestamp: Unix 时间戳
        - error: 如果有错误，错误信息
    """
    try:
        now = datetime.now()
        
        return {
            "success": True,
            "datetime": now.isoformat(),
            "formatted": now.strftime("%Y年%m月%d日 %H:%M:%S"),
            "timestamp": now.timestamp(),
            "error": None,
        }
    except Exception as e:
        return {
            "success": False,
            "datetime": None,
            "formatted": None,
            "timestamp": None,
            "error": f"获取时间时出错: {str(e)}",
        }


# 导出工具实例
get_time_tool = get_current_time
