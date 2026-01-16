"""获取当前时间工具"""

from datetime import datetime
from langchain_core.tools import tool


@tool
def get_current_time(timezone: str = "Asia/Shanghai") -> dict:
    """
    获取当前时间的工具。
    
    Args:
        timezone: 时区字符串，默认为 "Asia/Shanghai" (北京时间)
                   支持的时区包括：Asia/Shanghai, UTC, America/New_York, Europe/London 等
        
    Returns:
        包含当前时间的字典：
        - success: 是否成功
        - datetime: 当前日期时间字符串 (ISO 格式)
        - formatted: 格式化的日期时间字符串
        - timestamp: Unix 时间戳
        - timezone: 时区信息
        - error: 如果有错误，错误信息
    """
    # 验证并清理时区参数
    if not timezone or not isinstance(timezone, str):
        timezone = "Asia/Shanghai"
    
    # 清理可能的额外引号
    timezone = timezone.strip().strip("\"'")
    
    try:
        import pytz
        tz = pytz.timezone(timezone)
        now = datetime.now(tz)
        
        return {
            "success": True,
            "datetime": now.isoformat(),
            "formatted": now.strftime("%Y年%m月%d日 %H:%M:%S %Z"),
            "timestamp": now.timestamp(),
            "timezone": timezone,
            "error": None,
        }
    except ImportError:
        # 如果 pytz 不可用，使用本地时间
        now = datetime.now()
        return {
            "success": True,
            "datetime": now.isoformat(),
            "formatted": now.strftime("%Y年%m月%d日 %H:%M:%S"),
            "timestamp": now.timestamp(),
            "timezone": "Local",
            "error": None,
        }
    except Exception as e:
        return {
            "success": False,
            "datetime": None,
            "formatted": None,
            "timestamp": None,
            "timezone": timezone,
            "error": f"获取时间时出错: {str(e)}",
        }


# 导出工具实例
get_time_tool = get_current_time
