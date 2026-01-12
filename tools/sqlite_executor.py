"""SQLite 执行工具 - 执行 SQL 查询并返回结果"""

from langchain_core.tools import tool
import sqlite3
import os
import pandas as pd
from dotenv import load_dotenv
from typing import Optional

load_dotenv()


@tool
def execute_sql(sql: str, database_path: str = None) -> dict:
    """
    执行 SQL 查询并返回结果。
    
    Args:
        sql: 要执行的 SQL 语句
        database_path: SQLite 数据库路径，如果为 None 则使用环境变量中的路径
        
    Returns:
        包含查询结果的字典：
        - success: 是否成功
        - data: 查询结果（DataFrame 的字典表示）
        - columns: 列名列表
        - row_count: 行数
        - error: 如果有错误，错误信息
    """
    if database_path is None:
        database_path = os.getenv("DATABASE_PATH", "./data/example.db")
    
    # 安全检查：只允许 SELECT 查询
    sql_upper = sql.strip().upper()
    if not sql_upper.startswith("SELECT"):
        return {
            "success": False,
            "data": None,
            "columns": [],
            "row_count": 0,
            "error": "只允许执行 SELECT 查询",
        }
    
    try:
        conn = sqlite3.connect(database_path)
        
        # 使用 pandas 执行查询
        df = pd.read_sql_query(sql, conn)
        conn.close()
        
        # 转换为字典格式
        data = df.to_dict(orient="records")
        columns = df.columns.tolist()
        
        return {
            "success": True,
            "data": data,
            "columns": columns,
            "row_count": len(df),
            "error": None,
        }
    except sqlite3.Error as e:
        return {
            "success": False,
            "data": None,
            "columns": [],
            "row_count": 0,
            "error": f"SQLite 错误: {str(e)}",
        }
    except Exception as e:
        return {
            "success": False,
            "data": None,
            "columns": [],
            "row_count": 0,
            "error": f"执行 SQL 时出错: {str(e)}",
        }


# 导出工具实例
sqlite_executor_tool = execute_sql
