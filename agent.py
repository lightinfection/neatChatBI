"""基于 ReAct 模式的智能体核心"""

from langchain.agents import AgentExecutor, create_react_agent
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.tools import Tool
from langchain.memory import ConversationBufferMemory
from langchain_core.messages import HumanMessage, AIMessage
import os
from dotenv import load_dotenv
import json
import logging
import socket
from datetime import datetime
from typing import Optional, List, Dict, Union, Callable, Any

# 配置日志
def setup_logger(log_file: str = "logs/agent.log") -> logging.Logger:
    """设置日志记录器"""
    log_dir = os.path.dirname(log_file)
    if log_dir and not os.path.exists(log_dir):
        os.makedirs(log_dir)

    logger = logging.getLogger("ChatBIAgent")
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)

    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger


logger = setup_logger()

from tools import (
    analyze_intent,
    generate_sql,
    execute_sql,
    generate_echarts_config,
    web_search,
    rag_retrieve,
    get_current_time,
)
from tools.intent_analyzer import set_web_search_enabled

load_dotenv()


class ChatBIAgent:
    """ChatBI 智能体 - 基于 ReAct 模式，带长期记忆功能"""
    
    def __init__(self, database_path: str = None, useWebSearch: bool = False,
                 memory_file: str = "data/conversation_memory.pkl"):
        """
        初始化智能体
        
        Args:
            database_path: SQLite 数据库路径
            useWebSearch: 是否启用联网搜索
            memory_file: 记忆存储文件路径
        """
        logger.info("=" * 60)
        logger.info("ChatBIAgent 启动初始化")
        logger.info(f"数据库路径: {database_path}")
        logger.info(f"启用联网搜索: {useWebSearch}")
        logger.info(f"记忆文件: {memory_file}")
        
        try:
            self.database_path = database_path or os.getenv("DATABASE_PATH", "./data/example.db")
            logger.info(f"最终数据库路径: {self.database_path}")
            
            logger.info("正在初始化 LLM...")
            self.llm = self._get_llm()
            logger.info("LLM 初始化成功")
            
            # 设置联网搜索状态到 intent_analyzer
            self.web_search_available = useWebSearch and self._check_network_connectivity()
            set_web_search_enabled(self.web_search_available)
            logger.info(f"联网搜索可用性: {self.web_search_available}")
            
            # 初始化记忆管理器
            logger.info("正在初始化记忆管理器...")
            self.memory = ConversationBufferMemory(
                memory_key="history",
                return_messages=True
            )
            logger.info("记忆管理器初始化成功")

            logger.info("正在创建工具列表...")
            self.tools = self._create_tools()
            logger.info(f"工具列表创建成功，共 {len(self.tools)} 个工具")

            logger.info("正在创建 Agent...")
            self.agent = self._create_agent()
            logger.info("Agent 创建成功")

            logger.info("ChatBIAgent 初始化完成")
            logger.info("=" * 60)
        except Exception as e:
            logger.error(f"ChatBIAgent 初始化失败: {str(e)}")
            logger.exception("详细错误信息:")
            raise

    def _check_network_connectivity(self) -> bool:
        """
        检查是否能连接到 DuckDuckGo 搜索引擎
        
        Returns:
            bool: 网络是否可用
        """
        try:
            # 尝试连接到 DuckDuckGo 的 DNS 服务器
            socket.setdefaulttimeout(5)
            socket.socket(socket.AF_INET, socket.SOCK_STREAM).connect(("duckduckgo.com", 443))
            return True
        except Exception:
            return False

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

    def _get_ai_message_context(self) -> str:
        """
        从 memory 中提取 AIMessage 的 contents 作为上下文信息

        Returns:
            str: 拼接的 AI 历史回复内容，用于传递给 sql_generator
        """
        try:
            messages = self.memory.chat_memory.messages

            # 提取所有 AIMessage 的 contents
            ai_contents = []
            for msg in messages:
                if isinstance(msg, AIMessage):
                    content = msg.content
                    # 过滤掉工具调用相关的日志内容
                    if content and not content.startswith("[ACTION]"):
                        ai_contents.append(content)

            if not ai_contents:
                return None

            # 拼接最近的几条 AI 消息（最多3条，避免过长）
            recent_contents = ai_contents[-3:] if len(ai_contents) > 3 else ai_contents
            context = "\n---\n".join(recent_contents)

            logger.debug(f"提取到 {len(ai_contents)} 条 AI 消息上下文，传递给 sql_generator")
            return context

        except Exception as e:
            logger.warning(f"提取 AI 消息上下文失败: {str(e)}")
            return None

    def _create_tools(self):
        """创建工具列表"""
        logger.info("开始创建工具列表")

        def intent_analyzer_wrapper(query: str) -> str:
            """意图分析工具包装器"""
            logger.info(f"[ACTION] 执行 intent_analyzer")
            logger.debug(f"[ACTION INPUT] query: {query}")

            result = analyze_intent.invoke({"user_query": query})

            try:
                result_dict = json.loads(result) if isinstance(result, str) else result
                logger.info(f"[ACTION RESULT] intent_analyzer")
                logger.info(f"  - 意图类型: {result_dict.get('intent_type', 'unknown')}")
            except Exception:
                logger.info(f"[ACTION RESULT] intent_analyzer: {result}")

            return json.dumps(result, ensure_ascii=False, indent=2)
        
        def sql_generator_wrapper(query: str) -> str:
            """SQL 生成工具包装器"""
            logger.info(f"[ACTION] 执行 sql_generator")
            logger.debug(f"[ACTION INPUT] query: {query}")

            # 从 memory 中提取 AIMessage 的 contents 作为上下文
            context = self._get_ai_message_context()
            print("context:", context)
            # 构建调用参数
            invoke_params = {
                "user_query": query,
                "database_path": self.database_path,
            }

            # 只有当 context 不为 None 时才传入
            if context:
                invoke_params["context"] = context

            result = generate_sql.invoke(invoke_params)

            try:
                result_dict = json.loads(result) if isinstance(result, str) else result
                sql = result_dict.get("sql", "")
                logger.info(f"[ACTION RESULT] sql_generator")
                logger.info(f"  - 生成的SQL: {sql}")
            except Exception:
                logger.info(f"[ACTION RESULT] sql_generator: {result}")

            return json.dumps(result, ensure_ascii=False, indent=2)
        
        def sql_executor_wrapper(sql: str) -> str:
            """SQL 执行工具包装器"""
            logger.info(f"[ACTION] 执行 sql_executor")
            logger.debug(f"[ACTION INPUT] sql: {sql}")

            result = execute_sql.invoke({
                "sql": sql,
                "database_path": self.database_path,
            })

            try:
                result_dict = json.loads(result) if isinstance(result, str) else result
                success = result_dict.get("success", False)
                row_count = len(result_dict.get("results", []))
                logger.info(f"[ACTION RESULT] sql_executor")
                logger.info(f"  - 执行成功: {success}")
                logger.info(f"  - 返回行数: {row_count}")
            except Exception:
                logger.info(f"[ACTION RESULT] sql_executor: {result}")

            return json.dumps(result, ensure_ascii=False, indent=2)
        
        def visualization_wrapper(input_str: str) -> str:
            """可视化工具包装器"""
            logger.info(f"[ACTION] 执行 visualization")
            logger.debug(f"[ACTION INPUT] params: {input_str}")

            try:
                params = json.loads(input_str)
                result = generate_echarts_config.invoke(params)
                logger.info(f"[ACTION RESULT] visualization")
                logger.info(f"  - 图表类型: {params.get('chart_type', 'unknown')}")
            except Exception as e:
                logger.error(f"[ACTION ERROR] visualization: {str(e)}")
                return json.dumps({"error": "可视化工具参数格式错误"}, ensure_ascii=False)

            return json.dumps(result, ensure_ascii=False, indent=2)

        def web_search_wrapper(query: str) -> str:
            """联网搜索工具包装器"""
            logger.info(f"[ACTION] 执行 web_search")
            logger.debug(f"[ACTION INPUT] query: {query}")

            result = web_search.invoke({"query": query})

            try:
                result_dict = json.loads(result) if isinstance(result, str) else result
                success = result_dict.get("success", False)
                result_count = len(result_dict.get("results", []))
                logger.info(f"[ACTION RESULT] web_search")
                logger.info(f"  - 搜索成功: {success}")
                logger.info(f"  - 结果数量: {result_count}")
            except Exception:
                logger.info(f"[ACTION RESULT] web_search: {result}")

            return json.dumps(result, ensure_ascii=False, indent=2)

        def get_time_wrapper(_: str = "") -> str:
            """获取当前时间工具包装器"""
            logger.info(f"[ACTION] 执行 get_current_time")

            result = get_current_time.invoke({})

            try:
                result_dict = json.loads(result) if isinstance(result, str) else result
                success = result_dict.get("success", False)
                formatted_time = result_dict.get("formatted", "")
                logger.info(f"[ACTION RESULT] get_current_time")
                logger.info(f"  - 获取成功: {success}")
                logger.info(f"  - 当前时间: {formatted_time}")
            except Exception:
                logger.info(f"[ACTION RESULT] get_current_time: {result}")

            return json.dumps(result, ensure_ascii=False, indent=2)
        
        def rag_retrieve_wrapper(query: str) -> str:
            """RAG 检索工具包装器"""
            result = rag_retrieve.invoke({
                "query": query,
                "top_k": 10  # 默认返回5个相似文档
            })
            return json.dumps(result, ensure_ascii=False, indent=2)

        tools = [
            Tool(
                name="intent_analyzer",
                func=intent_analyzer_wrapper,
                description="分析用户输入的自然语言意图，判断需要执行哪些操作（RAG知识库查询、数据库查询、数据可视化、联网搜索等）。输入：用户的自然语言查询。",
            ),
            Tool(
                name="rag_retrieve",
                func=rag_retrieve_wrapper,
                description="当用户的问题需要参考知识库文档时使用此工具（比如产品文档、业务规则、历史问答等）。输入：用户的自然语言查询。",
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
                name="get_current_time",
                func=get_time_wrapper,
                description="获取当前本地时间。无需输入参数，直接调用即可返回当前日期和时间。",
            ),
        ]

        logger.debug(f"基础工具列表创建完成，共 {len(tools)} 个工具")
        if not self.web_search_available:
            return tools

        tools.append(
            Tool(
                name="web_search",
                func=web_search_wrapper,
                description="使用联网搜索工具查询信息。当用户的问题与数据库无关时或当前回答需要补充时使用此工具。输入：搜索查询字符串。"
            )
        )
        logger.info(f"联网搜索可用，已添加 web_search 工具，最终工具数量: {len(tools)}")
        return tools
    
    def _create_agent(self):
        """创建 ReAct Agent"""
        logger.info("开始创建 ReAct Agent")

        # try:
        #     from langchain import hub
        #     prompt = hub.pull("hwchase17/react")
        #     logger.info("使用 LangChain Hub 的 vanilla react prompt")
        # except Exception as e:
        # logger.warning(f"无法从 Hub 获取 prompt，使用自定义 prompt: {str(e)}")
        prompt = PromptTemplate.from_template("""你是一个智能数据分析助手，可以帮助用户查询数据库、生成可视化图表，以及回答一般性问题。

你可以使用以下工具：
{tools}

工具名称列表：{tool_names}

使用工具时，请遵循以下格式：
Thought: 我需要思考一下用户想要什么
Action: 工具名称
Action Input: 工具的输入参数（必须包含完整的历史对话上下文）
Observation: 工具返回的结果

当你得到最终答案时，使用以下格式：
Thought: 我现在知道答案了
Final Answer: 你的回答

重要提示：
1. 首先使用 intent_analyzer 分析用户意图
2. **调用工具时，Action Input 必须包含完整的输入内容（包含历史对话），而不是仅仅传递当前问题**
3. 如果用户需要查询信息，优先使用 rag_retrieve 工具，调用 rag_retrieve 后，要基于返回的 documents 内容生成回答，尽量少添加任何未在文档中出现的信息
4. 如果用户想要查询数据库：
   - 使用 sql_generator 生成 SQL
   - 使用 sql_executor 执行 SQL
   - 如果用户要求可视化，使用 visualization 生成图表配置
5. 如果用户的问题与数据库和知识库无关，先判断是否可以连接网络，如果可以，使用 web_search 进行联网搜索，如果不能，使用 general_chat 回答用户
6. 考虑之前的对话历史来更好地理解当前问题
7. 始终用中文回答用户

开始！

Question: {input}
History: {history}
Thought: {agent_scratchpad}""")
        logger.info("使用自定义 react prompt")

        try:
            agent = create_react_agent(self.llm, self.tools, prompt)
            logger.info("ReAct Agent 创建成功")
        except Exception as e:
            logger.error(f"创建 ReAct agent 失败: {str(e)}")
            raise Exception(f"无法创建 ReAct agent: {str(e)}")
        
        agent_executor = AgentExecutor(
            agent=agent,
            tools=self.tools,
            memory=self.memory,
            verbose=True,
            handle_parsing_errors=True,
            max_iterations=10
        )
        
        logger.info("AgentExecutor 创建成功")
        return agent_executor
    
    def run(self, user_query: str) -> str:
        """
        运行智能体处理用户查询
        
        Args:
            user_query: 用户的自然语言查询
            
        Returns:
            智能体的回答
        """
        logger.info("=" * 60)
        logger.info(f"开始处理用户查询:{user_query}")
        
        try: 
            result = self.agent.invoke({"input": user_query})
            output = result.get("output", "抱歉，我无法处理您的请求。")

            logger.info(f"Agent 执行完成")
            logger.info(f"最终输出: {output[:200]}..." if len(output) > 200 else f"最终输出: {output}")

            # 保存对话到记忆
            self.memory.save_context(
                {"input": user_query},
                {"output": output}
            )

            print("=" * 60)
            return output
        
        except Exception as e:
            logger.error(f"处理请求时出错: {str(e)}")
            logger.exception("详细错误信息:")
            print("=" * 60)
            return f"处理请求时出错: {str(e)}"