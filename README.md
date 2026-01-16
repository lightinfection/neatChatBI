# OptimaxChatBI - 智能数据分析助手

.
├── agent.py                     # 智能代理核心逻辑  
├── chroma_db/                   # Chroma向量数据库存储目录  
│   └── (RandomName···)/           # Chroma自动生成的唯一实例目录  
│   └── chroma.sqlite3           # Chroma数据库文件  
├── data/                        # 数据存储目录  
│   └── pdf_docs/                # PDF文档存储路径  
│   └── example.db               # 示例数据库文件  
├── init_rag_db.py               # RAG数据库初始化脚本  
├── main.py                      # 项目入口文件  
├── pyproject.toml               # 项目依赖配置文件  
├── README.md                    # 项目说明文档  
├── tools/                       # 工具模块目录  
│   ├── \__init\__.py              # 工具包初始化文件  
│   ├── intent_analyzer.py       # 意图分析工具  
│   ├── pdf_loader.py            # PDF文档加载工具  
│   ├── rag_tools.py             # RAG相关工具  
│   ├── sql_generator.py         # SQL生成工具  
│   ├── sqlite_executor.py       # SQLite执行工具  
│   ├── visualization.py         # 可视化工具  
│   └── web_search.py            # 网络搜索工具  
├── .env                         # 本地环境变量  
└── uv.lock                      # 依赖版本锁文件  