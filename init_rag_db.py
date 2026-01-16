"""初始化 RAG 知识库 - 包含PDF文件"""
from tools.rag_tools import rag_add_documents, rag_add_pdf_documents
import os
from dotenv import load_dotenv

load_dotenv()

def init_rag_knowledge_base():
    """初始化知识库（含文本+PDF）"""
    # 1. 原有文本文档入库（保留）
    test_documents = [
        """OptimaxChatBI 使用说明：
1. 支持 SQLite 数据库查询，仅允许执行 SELECT 语句
2. 可视化功能支持柱状图、折线图、饼图、散点图
""",
        """业务规则：
1. 销售数据统计规则：仅统计已付款的订单
2. 客户分类标准：年消费 > 10万元为高价值客户
"""
    ]
    text_result = rag_add_documents.invoke({
        "texts": test_documents,
        "metadatas": [{"source": "text_usage.md"}, {"source": "text_rules.md"}]
    })
    if text_result["success"]:
        print(f"✅ 文本文档入库成功，添加了 {text_result['added_doc_count']} 个片段")
    else:
        print(f"❌ 文本文档入库失败: {text_result['error']}")

    # 2. PDF文档入库（核心新增）
    pdf_result = rag_add_pdf_documents.invoke({
        # 可选：指定单个PDF文件
        # "pdf_path": "./data/pdf_docs/业务规则.pdf",
        # 或加载目录下所有PDF（推荐）
        "directory": os.getenv("PDF_DOCUMENTS_DIRECTORY"),
        "recursive": False
    })
    if pdf_result["success"]:
        print(f"✅ PDF文档入库成功：原始{pdf_result['original_pdf_pages']}页 → 分割为{pdf_result['split_doc_count']}个片段")
    else:
        print(f"❌ PDF文档入库失败: {pdf_result['error']}")

if __name__ == "__main__":
    # 关键修复：调用的函数名和定义的函数名保持一致
    init_rag_knowledge_base()