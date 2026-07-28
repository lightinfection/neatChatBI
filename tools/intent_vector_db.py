"""意图向量库工具 - 基于 SentenceTransformer 的语义相似度匹配

该模块提供意图识别功能，通过预定义的意图向量库与用户输入进行余弦相似度计算，
实现快速意图分类。适用于作为 intent_analyzer 的快速匹配后备方案。
"""

from typing import List, Dict, Tuple, Optional
from langchain_core.tools import tool
import numpy as np
import os
import json
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()

# --------------------------
# 意图向量库配置
# --------------------------

# 预定义意图库
INTENT_LIBRARY = {
    "database_query": {
        "description": "数据库查询",
        "examples": [
            "查询销售数据",
            "统计订单数量",
            "获取客户信息",
            "查看销售报表",
            "有多少订单",
            "本月销售额",
            "客户消费统计",
            "产品库存查询",
            "查询最近七天的数据",
            "按地区统计销售额"
        ],
        "requires_sql": True,
        "requires_visualization": False,
        "requires_web_search": False
    },
    "data_visualization": {
        "description": "数据可视化",
        "examples": [
            "生成图表",
            "绘制柱状图",
            "制作折线图",
            "显示饼图",
            "可视化销售趋势",
            "用图表展示数据",
            "生成统计图",
            "绘制散点图",
            "制作趋势图",
            "显示数据分布"
        ],
        "requires_sql": True,
        "requires_visualization": True,
        "requires_web_search": False
    },
    "web_search": {
        "description": "联网搜索",
        "examples": [
            "搜索最新新闻",
            "查询天气",
            "搜索相关信息",
            "查找资料",
            "联网搜索",
            "获取最新资讯",
            "搜索网络信息",
            "查找答案",
            "搜索互联网",
            "获取外部信息"
        ],
        "requires_sql": False,
        "requires_visualization": False,
        "requires_web_search": True
    },
    "general_chat": {
        "description": "一般对话",
        "examples": [
            "你好",
            "今天天气怎么样",
            "谢谢",
            "再见",
            "你是谁",
            "有什么功能",
            "介绍一下",
            "帮助信息",
            "问候",
            "闲聊"
        ],
        "requires_sql": False,
        "requires_visualization": False,
        "requires_web_search": False
    }
}

# 默认配置
DEFAULT_MODEL_NAME = os.getenv("SENTENCE_TRANSFORMER_MODEL", "paraphrase-multilingual-MiniLM-L12-v2")
VECTOR_DB_DIR = os.getenv("INTENT_VECTOR_DB_DIR", "./data/intent_vector_db")


# --------------------------
# 向量库管理类
# --------------------------

class IntentVectorDB:
    """意图向量库管理器"""

    _instance = None
    _model = None
    _vectors = None
    _intents = None
    _intent_examples = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if self._vectors is None:
            self._load_or_create_db()

    def _load_model(self) -> SentenceTransformer:
        """加载 SentenceTransformer 模型"""
        if self._model is None:
            print(f"[IntentVectorDB] 加载模型: {DEFAULT_MODEL_NAME}")
            self._model = SentenceTransformer(DEFAULT_MODEL_NAME)
        return self._model

    def _load_or_create_db(self):
        """加载现有向量库或创建新的"""
        db_path = self._get_db_path()
        model = self._load_model()

        if os.path.exists(db_path):
            self._load_db(db_path)
        else:
            self._create_db(model, db_path)

    def _get_db_path(self) -> str:
        """获取向量库文件路径"""
        os.makedirs(VECTOR_DB_DIR, exist_ok=True)
        return os.path.join(VECTOR_DB_DIR, "intent_vectors.npz")

    def _get_metadata_path(self) -> str:
        """获取元数据文件路径"""
        return os.path.join(VECTOR_DB_DIR, "intent_metadata.json")

    def _create_db(self, model: SentenceTransformer, db_path: str):
        """创建意图向量库"""
        print("[IntentVectorDB] 创建新的意图向量库")

        # 收集所有意图及其示例
        all_intents = []
        all_examples = []
        intent_mapping = []

        for intent_name, intent_info in INTENT_LIBRARY.items():
            for example in intent_info["examples"]:
                all_intents.append(intent_name)
                all_examples.append(example)
                intent_mapping.append({
                    "intent": intent_name,
                    "description": intent_info["description"],
                    "requires_sql": intent_info["requires_sql"],
                    "requires_visualization": intent_info["requires_visualization"],
                    "requires_web_search": intent_info["requires_web_search"]
                })

        # 生成嵌入向量
        print(f"[IntentVectorDB] 生成 {len(all_examples)} 个示例的嵌入向量")
        embeddings = model.encode(all_examples, show_progress_bar=True)

        # 保存向量和元数据
        np.savez(db_path, vectors=embeddings)
        with open(self._get_metadata_path(), "w", encoding="utf-8") as f:
            json.dump({
                "intents": all_intents,
                "examples": all_examples,
                "mapping": intent_mapping,
                "model_name": DEFAULT_MODEL_NAME
            }, f, ensure_ascii=False, indent=2)

        # 初始化实例变量
        self._vectors = embeddings
        self._intents = all_intents
        self._intent_examples = all_examples
        self._intent_mapping = intent_mapping

        print(f"[IntentVectorDB] 向量库创建完成，共 {len(all_examples)} 个示例向量")

    def _load_db(self, db_path: str):
        """加载现有向量库"""
        print(f"[IntentVectorDB] 加载现有向量库: {db_path}")

        # 加载向量
        data = np.load(db_path)
        self._vectors = data["vectors"]

        # 加载元数据
        with open(self._get_metadata_path(), "r", encoding="utf-8") as f:
            metadata = json.load(f)

        self._intents = metadata["intents"]
        self._intent_examples = metadata["examples"]
        self._intent_mapping = metadata["mapping"]

        print(f"[IntentVectorDB] 向量库加载完成，共 {len(self._vectors)} 个示例向量")

    def find_similar_intents(self, query: str, top_k: int = 5) -> List[Dict]:
        """查找最相似的意图

        Args:
            query: 用户查询文本
            top_k: 返回前 k 个最相似的示例

        Returns:
            相似意图列表，每个包含 intent 信息和相似度分数
        """
        model = self._load_model()

        # 生成查询的嵌入向量
        query_embedding = model.encode([query])

        # 计算余弦相似度
        similarities = cosine_similarity(query_embedding, self._vectors)[0]

        # 获取 top_k 个最相似的示例
        top_indices = np.argsort(similarities)[::-1][:top_k]

        results = []
        for idx in top_indices:
            results.append({
                "intent": self._intents[idx],
                "example": self._intent_examples[idx],
                "similarity": float(similarities[idx]),
                "description": self._intent_mapping[idx]["description"],
                "requires_sql": self._intent_mapping[idx]["requires_sql"],
                "requires_visualization": self._intent_mapping[idx]["requires_visualization"],
                "requires_web_search": self._intent_mapping[idx]["requires_web_search"]
            })

        return results

    def get_dominant_intent(self, query: str, threshold: float = 0.5) -> Dict:
        """获取主导意图

        Args:
            query: 用户查询文本
            threshold: 相似度阈值，低于此值的意图将不返回

        Returns:
            主导意图信息
        """
        similar_intents = self.find_similar_intents(query, top_k=10)

        if not similar_intents:
            return {
                "intent_type": "general_chat",
                "requires_sql": False,
                "requires_visualization": False,
                "requires_web_search": False,
                "confidence": 0.0,
                "summary": "无法识别意图",
                "matched_examples": []
            }

        # 聚合相同意图的相似度分数
        intent_scores = {}
        for item in similar_intents:
            intent = item["intent"]
            if intent not in intent_scores:
                intent_scores[intent] = []
            intent_scores[intent].append(item["similarity"])

        # 计算每个意图的平均相似度
        intent_averages = {}
        for intent, scores in intent_scores.items():
            intent_averages[intent] = sum(scores) / len(scores)

        # 选择得分最高的意图
        dominant_intent = max(intent_averages, key=intent_averages.get)
        max_score = intent_averages[dominant_intent]

        # 获取该意图的详细信息
        intent_info = INTENT_LIBRARY.get(dominant_intent, {})

        # 获取匹配的示例
        matched_examples = [
            {"example": item["example"], "similarity": item["similarity"]}
            for item in similar_intents[:5]
            if item["intent"] == dominant_intent
        ]

        return {
            "intent_type": dominant_intent,
            "requires_sql": intent_info.get("requires_sql", False),
            "requires_visualization": intent_info.get("requires_visualization", False),
            "requires_web_search": intent_info.get("requires_web_search", False),
            "confidence": float(max_score),
            "summary": f"匹配到 {dominant_intent} 意图",
            "matched_examples": matched_examples
        }


# --------------------------
# LangChain 工具
# --------------------------

# 单例实例
_intent_vector_db = None


def _get_intent_db() -> IntentVectorDB:
    """获取意图向量库单例实例"""
    global _intent_vector_db
    if _intent_vector_db is None:
        _intent_vector_db = IntentVectorDB()
    return _intent_vector_db


@tool
def analyze_intent_by_vector(query: str) -> dict:
    """通过向量相似度分析用户意图

    使用 SentenceTransformer 生成语义嵌入，通过余弦相似度匹配预定义的意图示例库，
    快速识别用户的意图类型。适用于意图识别的快速匹配场景。

    Args:
        query: 用户的自然语言查询

    Returns:
        包含意图分析结果的字典：
        - intent_type: 意图类型（database_query, data_visualization, web_search, general_chat）
        - requires_sql: 是否需要生成和执行 SQL
        - requires_visualization: 是否需要数据可视化
        - requires_web_search: 是否需要联网搜索
        - confidence: 置信度（0-1）
        - summary: 意图摘要
        - matched_examples: 匹配的示例列表
    """
    try:
        intent_db = _get_intent_db()
        result = intent_db.get_dominant_intent(query, threshold=0.3)

        print(f"[IntentVectorDB] 意图分析结果: {result['intent_type']}, 置信度: {result['confidence']:.4f}")

        return result

    except Exception as e:
        print(f"[IntentVectorDB] 意图分析失败: {str(e)}")
        return {
            "intent_type": "general_chat",
            "requires_sql": False,
            "requires_visualization": False,
            "requires_web_search": False,
            "confidence": 0.0,
            "summary": f"意图分析失败，回退到一般对话: {str(e)}",
            "matched_examples": []
        }


@tool
def rebuild_intent_vector_db() -> dict:
    """重建意图向量库

    重新生成所有意图的嵌入向量并保存到本地。
    当意图示例更新或模型变化时需要调用此函数。

    Returns:
        操作结果字典
    """
    try:
        global _intent_vector_db

        # 删除现有向量库
        db_path = os.path.join(VECTOR_DB_DIR, "intent_vectors.npz")
        metadata_path = os.path.join(VECTOR_DB_DIR, "intent_metadata.json")

        if os.path.exists(db_path):
            os.remove(db_path)
        if os.path.exists(metadata_path):
            os.remove(metadata_path)

        # 重置单例
        _intent_vector_db = None

        # 重新创建
        intent_db = _get_intent_db()

        return {
            "success": True,
            "vector_count": len(intent_db._vectors) if intent_db._vectors else 0,
            "message": "意图向量库重建成功"
        }

    except Exception as e:
        return {
            "success": False,
            "error": f"重建意图向量库失败: {str(e)}"
        }


@tool
def find_similar_intents_tool(query: str, top_k: int = 5) -> dict:
    """查找最相似的意图示例

    返回与用户查询最相似的预定义意图示例列表，用于调试和分析。

    Args:
        query: 用户查询文本
        top_k: 返回前 k 个最相似的示例

    Returns:
        相似意图列表字典
    """
    try:
        intent_db = _get_intent_db()
        results = intent_db.find_similar_intents(query, top_k=top_k)

        return {
            "success": True,
            "query": query,
            "results": results
        }

    except Exception as e:
        return {
            "success": False,
            "error": f"查找相似意图失败: {str(e)}"
        }


# 导出工具实例
intent_vector_tool = analyze_intent_by_vector
rebuild_intent_vector_db_tool = rebuild_intent_vector_db
find_similar_intents_tool_func = find_similar_intents_tool
