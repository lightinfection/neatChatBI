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
def generate_sql(user_query: str, database_path: str = None, context: str = None) -> dict:
    """
    根据自然语言查询生成 SQL 语句。

    Args:
        user_query: 用户的自然语言查询
        database_path: SQLite 数据库路径，如果为 None 则使用环境变量中的路径
        context: 历史对话上下文信息，用于多轮对话查询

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

        # 构建上下文信息
        context_section = ""
        if context:
            context_section = f"""
【历史对话上下文】（如果当前查询引用了上下文中的信息，请直接使用这些值进行查询）：
{context}

注意：如果用户的问题引用了上下文中的实体（如"这位客户"、"该产品"、"他/她"、"它"等），
必须直接使用上下文提供的值，而不是通过 JOIN 重新关联表来获取这些值。
"""

        prompt = f"""你是一个 SQL 专家。根据用户查询和数据库结构，生成正确的 SQLite SQL 查询语句。

数据库结构：
{schema}
{context_section}

用户查询：{user_query}

要求：
1. 只生成 SQL 语句，不要包含其他解释
2. 确保 SQL 语法正确，符合 SQLite 标准
3. 如果查询涉及聚合函数，确保使用 GROUP BY
4. 如果用户要求排序，使用 ORDER BY
5. 只返回 SQL 语句，不要包含 markdown 代码块标记

【重要】上下文利用规则：
1. **何时使用上下文**：只有当用户查询**明确引用**上下文中的实体时（如"这位客户"、"该订单"、"他的信息"、"它"、"这款产品"、"之前提到的XX"等），才需要使用上下文中的值。

2. **何时忽略上下文**：如果用户查询是**独立的、全新的查询**，与上下文**没有明显关联**，必须**完全忽略**上下文内容，直接根据用户查询生成 SQL。

正确示例（使用上下文）：
- 上下文提供：客户名称 = "张三"
  用户查询："查询这位客户的联系方式"
  正确 SQL: SELECT phone, email FROM 客户 WHERE 姓名 = "张三"
  错误 SQL: SELECT c.phone, c.email FROM 客户 c JOIN 订单 o ON c.客户ID = o.客户ID WHERE c.姓名 = "张三"  # 不必要的 JOIN

- 上下文提供：订单ID = 1001
  用户查询："这个订单的总金额是多少"
  正确 SQL: SELECT 总金额 FROM 订单 WHERE 订单ID = 1001

- 上下文提供：产品名称 = "iPhone 15"
  用户查询："这款产品的库存还有多少"
  正确 SQL: SELECT 库存数量 FROM 产品 WHERE 产品名称 = "iPhone 15"

正确示例（忽略上下文）：
- 上下文提供：客户名称 = "张三"，订单信息等
  用户查询："查询所有女性客户的列表"
  正确 SQL: SELECT * FROM 客户 WHERE 性别 = '女'
  错误 SQL: SELECT * FROM 客户 WHERE 姓名 = '张三' AND 性别 = '女'  # 错误地使用了上下文

- 上下文提供：某个订单的详细信息
  用户查询："去年总销售额是多少"
  正确 SQL: SELECT SUM(总金额) FROM 订单 WHERE date >= DATE('now', '-1 year')
  错误 SQL: SELECT SUM(总金额) FROM 订单 WHERE 订单ID = 1001  # 错误地关联到之前的订单

- 上下文提供：某个产品的信息
  用户查询："帮我查查今天的天气"
  正确 SQL: -- 这是一个 general_chat 问题，不需要生成 SQL
  错误 SQL: -- 不应该生成任何 SQL

【重要】时间范围查询处理规则：
当用户使用相对时间范围时，必须使用 SQLite 的 DATE('now') 函数动态计算日期，而不是硬编码具体日期。

相对时间关键词与 DATE('now') 的对应关系：
- "去年" 或 "去年一年" → DATE('now', '-1 year') 到 DATE('now')
- "上半年" 或 "上半年内" → DATE('now', 'start of year') 到 DATE('now', 'start of year', '+6 months', '-1 day')
- "下半年" 或 "下半年内" → DATE('now', 'start of year', '+6 months') 到 DATE('now', 'end of year')
- "过去N个月"（如"过去半年"、"过去3个月"）→ DATE('now', '-N month') 到 DATE('now')
- "过去N天"（如"过去一周"即过去7天、"过去30天"）→ DATE('now', '-N day') 到 DATE('now')
- "最近N个月" → 同上
- "最近N天" → 同上
- "本季度" → DATE('now', 'start of quarter') 到 DATE('now', 'end of quarter')
- "上季度" → DATE('now', 'start of quarter', '-3 month') 到 DATE('now', 'start of quarter', '-1 day')
- "本月" → DATE('now', 'start of month') 到 DATE('now')
- "上月" → DATE('now', 'start of month', '-1 month') 到 DATE('now', 'start of month', '-1 day')

正确示例：
- 用户查询"去年的销售数据" → WHERE date >= DATE('now', '-1 year') AND date <= DATE('now')
- 用户查询"上半年销售额" → WHERE date >= DATE('now', 'start of year') AND date <= DATE('now', 'start of year', '+6 months', '-1 day')
- 用户查询"过去3个月的数据" → WHERE date >= DATE('now', '-3 month') AND date <= DATE('now')

错误示例（禁止使用）：
- WHERE date >= '2024-01-01' AND date <= '2024-12-31'  # 硬编码具体日期
- WHERE date BETWEEN '2024-01-01' AND '2024-12-31'    # 硬编码具体日期

重要：始终使用 DATE('now') 计算相对时间，确保 SQL 在任何时间执行都能返回正确的时间范围数据。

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
