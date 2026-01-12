"""基于 ReAct 模式的智能体核心"""

from langchain.agents import AgentExecutor, create_react_agent
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.tools import Tool
import os
from dotenv import load_dotenv
import json

from tools import (
    analyze_intent,
    generate_sql,
    execute_sql,
    generate_echarts_config,
    web_search,
)

load_dotenv()


class ChatBIAgent:
    """ChatBI 智能体 - 基于 ReAct 模式"""
    
    def __init__(self, database_path: str = None):
        """
        初始化智能体
        
        Args:
            database_path: SQLite 数据库路径
        """
        self.database_path = database_path or os.getenv("DATABASE_PATH", "./data/example.db")
        self.llm = self._get_llm()
        self.tools = self._create_tools()
        self.agent = self._create_agent()
        
    def _get_llm(self):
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
    
    def _create_tools(self):
        """创建工具列表"""
        # 包装工具以适配 LangChain Agent
        def intent_analyzer_wrapper(query: str) -> str:
            """意图分析工具包装器"""
            result = analyze_intent.invoke({"user_query": query})
            return json.dumps(result, ensure_ascii=False, indent=2)
        
        def sql_generator_wrapper(query: str) -> str:
            """SQL 生成工具包装器"""
            result = generate_sql.invoke({
                "user_query": query,
                "database_path": self.database_path,
            })
            return json.dumps(result, ensure_ascii=False, indent=2)
        
        def sql_executor_wrapper(sql: str) -> str:
            """SQL 执行工具包装器"""
            result = execute_sql.invoke({
                "sql": sql,
                "database_path": self.database_path,
            })
            return json.dumps(result, ensure_ascii=False, indent=2)
        
        def visualization_wrapper(input_str: str) -> str:
            """可视化工具包装器"""
            try:
                params = json.loads(input_str)
                result = generate_echarts_config.invoke(params)
                return json.dumps(result, ensure_ascii=False, indent=2)
            except:
                return json.dumps({"error": "可视化工具参数格式错误"}, ensure_ascii=False)
        
        def web_search_wrapper(query: str) -> str:
            """联网搜索工具包装器"""
            result = web_search.invoke({"query": query})
            return json.dumps(result, ensure_ascii=False, indent=2)
        
        tools = [
            Tool(
                name="intent_analyzer",
                func=intent_analyzer_wrapper,
                description="分析用户输入的自然语言意图，判断需要执行哪些操作（数据库查询、数据可视化、联网搜索等）。输入：用户的自然语言查询。",
            ),
            Tool(
                name="sql_generator",
                func=sql_generator_wrapper,
                description="根据自然语言查询生成 SQL 语句。输入：用户的自然语言查询。",
            ),
            Tool(
                name="sql_executor",
                func=sql_executor_wrapper,
                description="执行 SQL 查询并返回结果。输入：SQL 语句（必须是 SELECT 查询）。",
            ),
            Tool(
                name="visualization",
                func=visualization_wrapper,
                description="根据数据生成 ECharts 配置 JSON。输入：JSON 字符串，包含 data（数据列表）、columns（列名列表）、chart_type（图表类型，可选）、x_column（X轴列名，可选）、y_columns（Y轴列名列表，可选）、title（图表标题，可选）。",
            ),
            Tool(
                name="web_search",
                func=web_search_wrapper,
                description="使用联网搜索工具查询信息。当用户的问题与数据库无关时使用此工具。输入：搜索查询字符串。",
            ),
        ]
        
        return tools
    
    def _create_agent(self):
        """创建 ReAct Agent"""
        # 尝试使用 LangChain 0.3 的标准方式
        try:
            from langchain import hub
            # 尝试从 hub 获取 ReAct prompt
            try:
                prompt = hub.pull("hwchase17/react")
            except:
                # 如果 hub 不可用，使用自定义 prompt
                prompt = PromptTemplate.from_template("""你是一个智能数据分析助手，可以帮助用户查询数据库、生成可视化图表，以及回答一般性问题。

你可以使用以下工具：
{tools}

使用工具时，请遵循以下格式：
Thought: 我需要思考一下用户想要什么
Action: 工具名称
Action Input: 工具的输入参数
Observation: 工具返回的结果

当你得到最终答案时，使用以下格式：
Thought: 我现在知道答案了
Final Answer: 你的回答

重要提示：
1. 首先使用 intent_analyzer 分析用户意图
2. 如果用户想要查询数据库：
   - 使用 sql_generator 生成 SQL
   - 使用 sql_executor 执行 SQL
   - 如果用户要求可视化，使用 visualization 生成图表配置
3. 如果用户的问题与数据库无关，使用 web_search 进行联网搜索
4. 始终用中文回答用户

开始！

Question: {input}
Thought: {agent_scratchpad}""")
        except:
            # 使用自定义 prompt
            prompt = PromptTemplate.from_template("""你是一个智能数据分析助手，可以帮助用户查询数据库、生成可视化图表，以及回答一般性问题。

你可以使用以下工具：
{tools}

使用工具时，请遵循以下格式：
Thought: 我需要思考一下用户想要什么
Action: 工具名称
Action Input: 工具的输入参数
Observation: 工具返回的结果

当你得到最终答案时，使用以下格式：
Thought: 我现在知道答案了
Final Answer: 你的回答

重要提示：
1. 首先使用 intent_analyzer 分析用户意图
2. 如果用户想要查询数据库：
   - 使用 sql_generator 生成 SQL
   - 使用 sql_executor 执行 SQL
   - 如果用户要求可视化，使用 visualization 生成图表配置
3. 如果用户的问题与数据库无关，使用 web_search 进行联网搜索
4. 始终用中文回答用户

开始！

Question: {input}
Thought: {agent_scratchpad}""")
        
        try:
            agent = create_react_agent(self.llm, self.tools, prompt)
        except Exception as e:
            # 如果 create_react_agent 不可用，尝试使用 initialize_agent
            try:
                from langchain.agents import initialize_agent, AgentType
                agent_executor = initialize_agent(
                    self.tools,
                    self.llm,
                    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
                    verbose=True,
                    handle_parsing_errors=True,
                    max_iterations=10,
                )
                return agent_executor
            except:
                raise Exception(f"无法创建 ReAct agent: {str(e)}")
        
        agent_executor = AgentExecutor(
            agent=agent,
            tools=self.tools,
            verbose=True,
            handle_parsing_errors=True,
            max_iterations=10,
        )
        
        return agent_executor
    
    def run(self, user_query: str) -> str:
        """
        运行智能体处理用户查询
        
        Args:
            user_query: 用户的自然语言查询
            
        Returns:
            智能体的回答
        """
        try:
            result = self.agent.invoke({"input": user_query})
            return result.get("output", "抱歉，我无法处理您的请求。")
        except Exception as e:
            return f"处理请求时出错: {str(e)}"
