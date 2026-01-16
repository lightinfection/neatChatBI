"""RAG 工具 - 基于 Chroma + BGE-M3 的检索增强生成工具（优化版）"""
from typing import List, Dict, Any, Optional, Tuple
from langchain_core.tools import tool
from langchain_core.embeddings import Embeddings
# 替换为新的 Chroma 导入（消除警告）
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
import os
import httpx
import json
from dotenv import load_dotenv

load_dotenv()


# --------------------------
# 1. 自定义 BGE-M3 嵌入模型（适配硅基流动API）
# --------------------------
class BGE_M3_Embeddings(Embeddings):
    """适配硅基流动 API 的 BAAI-bge-m3 嵌入模型"""
    def __init__(
        self,
        api_key: str = None,
        api_url: str = None,
        model_name: str = None,
        batch_size: int = 32,
        dimensions: int = 1024,  # bge-m3 默认可输出1024维
    ):
        self.api_key = api_key or os.getenv("BGE_M3_API_KEY")
        self.api_url = api_url or os.getenv("BGE_M3_API_URL")
        self.model_name = model_name or os.getenv("BGE_M3_MODEL_NAME", "BAAI/bge-m3")
        self.batch_size = batch_size
        self.dimensions = dimensions

        if not self.api_key:
            raise ValueError("BGE_M3_API_KEY 未配置，请在 .env 文件中设置")
        if not self.api_url:
            raise ValueError("BGE_M3_API_URL 未配置，请在 .env 文件中设置")

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """批量嵌入文档（适配 LangChain Embeddings 接口）"""
        embeddings = []
        # 分批处理
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i+self.batch_size]
            batch_embeddings = self._get_embeddings(batch, input_type="document")
            embeddings.extend(batch_embeddings)
        return embeddings

    def embed_query(self, text: str) -> List[float]:
        """嵌入查询文本（适配 LangChain Embeddings 接口）"""
        return self._get_embeddings([text], input_type="query")[0]

    def _get_embeddings(self, texts: List[str], input_type: str = "document") -> List[List[float]]:
        """调用硅基流动 API 获取嵌入向量"""
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        data = {
            "model": self.model_name,
            "input": texts,
            "parameters": {
                "input_type": input_type,
                "dimensions": self.dimensions
            }
        }

        try:
            with httpx.Client(timeout=30) as client:
                response = client.post(
                    url=self.api_url,
                    headers=headers,
                    json=data
                )
                response.raise_for_status()
                result = response.json()

                # 解析嵌入结果（硅基流动 API 返回格式参考官方文档）
                embeddings = [item["embedding"] for item in result["data"]]
                return embeddings
        except Exception as e:
            raise ValueError(f"调用 BGE-M3 API 失败: {str(e)}")

# --------------------------
# 2. Chroma 向量库初始化工具（优化：增加持久化配置）
# --------------------------
def init_chroma_vectorstore() -> Chroma:
    """
    初始化 Chroma 向量数据库（单例模式）
    返回已初始化的 Chroma 实例
    """

    # 1. 初始化嵌入模型
    embeddings = BGE_M3_Embeddings()

    # 2. 配置 Chroma 持久化目录
    persist_directory = os.getenv("CHROMA_PERSIST_DIRECTORY", "./chroma_db")
    os.makedirs(persist_directory, exist_ok=True)

    # 3. 初始化 Chroma（LangChain 0.3 官方写法）
    chroma_db = Chroma(
        collection_name=os.getenv("CHROMA_COLLECTION_NAME", "chatbi_rag"),
        embedding_function=embeddings,  # 绑定 BGE-M3 嵌入模型
        persist_directory=persist_directory,
        # 优化：增加索引配置，提升检索速度和准确性
        collection_metadata={"hnsw:space": "cosine"}  # 使用余弦相似度（更适合文本检索）
    )
    return chroma_db

# --------------------------
# 3. 文本分割器
# --------------------------
def get_optimized_text_splitter() -> RecursiveCharacterTextSplitter:
    """
    文本分割器
    核心优化：
    1. 调整 chunk 大小，适配PDF长文档
    2. 增加更多中文分隔符，避免切割业务核心信息
    3. 保留标题与内容的关联性
    """
    return RecursiveCharacterTextSplitter(
        chunk_size=1500,          # 增大chunk，避免核心业务信息被切割
        chunk_overlap=200,        # 增大重叠，保留上下文关联
        separators=[
            "\n\n", "\n", "。", "！", "？", "；", "；", "，", "、",
            " ", "\t", "（", "）", "【", "】", "「", "」",  # 补充中文分隔符
            ".", "!", "?", ";", ",",  # 英文分隔符
        ],
        keep_separator=True,      # 保留分隔符，保证句子完整
        add_start_index=True,     # 添加起始索引，方便定位原文位置
    )

# --------------------------
# 4. RAG 检索工具（核心优化）
# --------------------------
@tool
def rag_retrieve(
    query: str,
    top_k: int = 10,  # 优化1：增加返回数量（从5→10）
    score_threshold: float = 0.3  # 优化2：设置相似度阈值，过滤低相关结果
) -> dict:
    """
    RAG 检索工具 - 根据查询文本从 Chroma 中检索相似文档（优化版）

    Args:
        query: 用户查询文本
        top_k: 返回最相似的k个文档（默认10，确保核心信息不遗漏）
        score_threshold: 相似度阈值（0-1），低于此值的结果会被过滤（默认0.5）

    Returns:
        检索结果字典：
        - success: 是否成功
        - documents: 检索到的文档列表（含内容、相似度分数）
        - filtered_count: 被过滤的低相似度文档数量
        - error: 错误信息（如果有）
    """
    try:
        # 初始化 Chroma
        chroma_db = init_chroma_vectorstore()

        # 优化3：使用带分数的相似性检索，支持阈值过滤
        results = chroma_db.similarity_search_with_score(
            query=query,
            k=top_k,
            # 优化4：增加检索过滤条件，仅返回PDF来源的文档（可选）
            # filter={"source_type": "pdf"}
        )

        # 优化5：过滤低相似度结果，保留核心信息
        filtered_docs = []
        filtered_count = 0
        for doc, score in results:
            # Chroma的cosine相似度分数越小越相似，转换为正向分数（1-score）
            normalized_score = 1 - score if score <= 1 else 0
            if normalized_score >= score_threshold:
                filtered_docs.append({
                    "content": doc.page_content,
                    "metadata": doc.metadata,
                    "similarity_score": normalized_score,  # 正向分数（0-1，越高越相似）
                    "original_score": float(score)  # 保留原始分数
                })
            else:
                filtered_count += 1

        # 优化6：按相似度排序（降序），确保最相关的结果在前
        filtered_docs = sorted(filtered_docs, key=lambda x: x["similarity_score"], reverse=True)

        return {
            "success": True,
            "documents": filtered_docs,
            "filtered_count": filtered_count,
            "error": None
        }
    except Exception as e:
        return {
            "success": False,
            "documents": [],
            "filtered_count": 0,
            "error": f"RAG 检索失败: {str(e)}"
        }

# --------------------------
# 4. 文档加载&入库工具（优化：使用新的文本分割器）
# --------------------------
@tool
def rag_add_documents(texts: List[str], metadatas: Optional[List[Dict]] = None) -> dict:
    """
    向 Chroma 中添加文档（初始化知识库）- 优化版
    """
    try:
        # 使用优化后的文本分割器
        text_splitter = get_optimized_text_splitter()

        # 转换为 Document 对象并分割
        docs = []
        for i, text in enumerate(texts):
            doc = Document(
                page_content=text,
                metadata=metadatas[i] if metadatas else {"source": f"doc_{i}"}
            )
            split_docs = text_splitter.split_documents([doc])
            docs.extend(split_docs)

        # 入库 Chroma
        chroma_db = init_chroma_vectorstore()
        chroma_db.add_documents(documents=docs)

        return {
            "success": True,
            "added_doc_count": len(docs),
            "error": None
        }
    except Exception as e:
        return {
            "success": False,
            "added_doc_count": 0,
            "error": f"添加文档失败: {str(e)}"
        }

# --------------------------
# 5. PDF文档批量入库工具（优化：使用新的文本分割器）
# --------------------------
@tool
def rag_add_pdf_documents(
    pdf_path: str = None,
    directory: str = None,
    recursive: bool = False
) -> dict:
    """
    加载PDF文件并入库Chroma（支持单个PDF或目录下所有PDF）- 优化版
    """
    try:
        from .pdf_loader import load_all_pdfs_in_directory, load_pdf_documents

        # 加载PDF文档
        if pdf_path:
            docs = load_pdf_documents(pdf_path)
        elif directory:
            docs = load_all_pdfs_in_directory(directory, recursive)
        else:
            docs = load_all_pdfs_in_directory(recursive=recursive)

        # 使用优化后的文本分割器
        text_splitter = get_optimized_text_splitter()
        split_docs = text_splitter.split_documents(docs)

        # 入库Chroma
        chroma_db = init_chroma_vectorstore()
        chroma_db.add_documents(documents=split_docs)

        return {
            "success": True,
            "original_pdf_pages": len(docs),
            "split_doc_count": len(split_docs),
            "error": None
        }
    except Exception as e:
        return {
            "success": False,
            "original_pdf_pages": 0,
            "split_doc_count": 0,
            "error": f"PDF入库失败: {str(e)}"
        }

# 导出工具实例
rag_retrieve_tool = rag_retrieve
rag_add_documents_tool = rag_add_documents
rag_add_pdf_documents_tool = rag_add_pdf_documents