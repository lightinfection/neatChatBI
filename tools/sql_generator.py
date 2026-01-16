"""SQL 生成工具 - 将自然语言转换为 SQL 查询"""

from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
import os
from dotenv import load_dotenv
import sqlite3
# from datetime import datetime, timedelta

load_dotenv()

# 生成结果检查，有时候llm无法将时间范围有效转换为对应sql
# def get_current_date() -> datetime:
#     now = datetime.now()
#     return({
#         "date": now.strftime("%Y-%m-%d"),
#         "time": now.strftime("%H:%M:%S"),
#         "timestamp": int(now.timestamp()),
#         "year": now.year,
#         "month": now.month,
#         "day": now.day,
#     })
    

def _get_llm():
    """获取 LLM 实例"""
    if os.getenv("OPENAI_API_KEY"):
        return ChatOpenAI(
            model=os.getenv("OPENAI_MODEL"),
            temperature=0,
            api_key=os.getenv("OPENAI_API_KEY"),
            base_url=os.getenv("OPENAI_BASE_URL"),
        )
    else:
        raise ValueError("请配置 OPENAI_API_KEY")


def _get_database_schema(db_path: str) -> str:
    """获取数据库表结构信息"""
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        # 获取所有表名
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
        tables = cursor.fetchall()
        
        schema_info = []
        for table in tables:
            table_name = table[0]
            # 获取表结构
            cursor.execute(f"PRAGMA table_info({table_name});")
            columns = cursor.fetchall()
            
            column_info = []
            for col in columns:
                col_name = col[1]
                col_type = col[2]
                column_info.append(f"{col_name} ({col_type})")
            
            schema_info.append(f"表 {table_name}:\n  - " + "\n  - ".join(column_info))
        
        conn.close()
        return "\n\n".join(schema_info)
    except Exception as e:
        return f"无法获取数据库结构: {str(e)}"


@tool
def generate_sql(user_query: str, database_path: str = None) -> dict:
    """
    根据自然语言查询生成 SQL 语句。
    
    Args:
        user_query: 用户的自然语言查询
        database_path: SQLite 数据库路径，如果为 None 则使用环境变量中的路径
        
    Returns:
        包含生成的 SQL 语句的字典：
        - sql: 生成的 SQL 语句
        - explanation: SQL 语句的解释
        - error: 如果有错误，错误信息
    """
    if database_path is None:
        database_path = os.getenv("DATABASE_PATH", "./data/example.db")
    
    try:
        # 获取数据库结构
        schema = _get_database_schema(database_path)
        
        llm = _get_llm()
        
        prompt = f"""你是一个 SQL 专家。根据用户查询和数据库结构，生成正确的 SQLite SQL 查询语句。

数据库结构：
{schema}

用户查询：{user_query}

要求：
1. 只生成 SQL 语句，不要包含其他解释
2. 确保 SQL 语法正确，符合 SQLite 标准
3. 如果查询涉及聚合函数，确保使用 GROUP BY
4. 如果用户要求排序，使用 ORDER BY
5. 只返回 SQL 语句，不要包含 markdown 代码块标记

SQL 查询："""

        response = llm.invoke(prompt)
        sql = response.content.strip()

        # 清理 SQL（移除可能的 markdown 代码块）
        if "```sql" in sql:
            sql = sql.split("```sql")[1].split("```")[0].strip()
        elif "```" in sql:
            sql = sql.split("```")[1].split("```")[0].strip()

        # 将换行符转换为空格，确保 SQL 为单行格式
        sql = sql.replace("\n", " ").strip()

        # 验证 SQL 基本格式
        if not sql.upper().startswith("SELECT"):
            return {
                "sql": "",
                "explanation": "",
                "error": "生成的 SQL 不是 SELECT 查询",
            }
        
        return {
            "sql": sql,
            "explanation": f"为查询 '{user_query}' 生成的 SQL 语句",
            "error": None,
        }
    except Exception as e:
        return {
            "sql": "",
            "explanation": "",
            "error": f"生成 SQL 时出错: {str(e)}",
        }


# 导出工具实例
sql_generator_tool = generate_sql
