"""PDF加载工具 - 解析PDF文件并转换为LangChain Document对象
适配LangChain 0.3+，使用Unstructured解析PDF
"""
from typing import List, Optional
from langchain_community.document_loaders import UnstructuredPDFLoader
from langchain_core.documents import Document
from langchain_community.vectorstores.utils import filter_complex_metadata  # 新增：导入过滤工具
import os
import logging
from dotenv import load_dotenv

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

# 加载环境变量
load_dotenv()

# Unstructured 配置
UNSTRUCTURED_MODE = os.getenv("UNSTRUCTURED_MODE", "paged")
LOG_TEXT_MAX_LENGTH = int(os.getenv("LOG_TEXT_MAX_LENGTH", 500))


def load_pdf_documents(
        pdf_file_path: str,
        page_numbers: Optional[List[int]] = None
) -> List[Document]:
    """
    加载单个PDF文件（使用Unstructured解析），提取文本并转换为Document对象
    支持复杂格式解析（表格、分栏、图片注释等）
    """
    # 1. 基础校验
    if not os.path.exists(pdf_file_path):
        raise FileNotFoundError(f"PDF文件不存在：{pdf_file_path}")

    supported_ext = [ext.strip() for ext in os.getenv("PDF_SUPPORTED_EXTENSIONS", ".pdf,.PDF").split(",")]
    file_ext = os.path.splitext(pdf_file_path)[1]
    if file_ext not in supported_ext:
        raise ValueError(f"不支持的文件格式：{file_ext}，仅支持{supported_ext}")

    # 2. 初始化Unstructured PDF加载器
    loader = UnstructuredPDFLoader(
        file_path=pdf_file_path,
        mode=UNSTRUCTURED_MODE,
    )

    # 3. 加载并过滤页码
    docs = loader.load()
    if page_numbers:
        valid_page_numbers = [p for p in page_numbers if 0 <= p < len(docs)]
        if not valid_page_numbers:
            raise IndexError(f"指定的页码超出范围，PDF总页数：{len(docs)}")
        docs = [docs[p] for p in valid_page_numbers]

    # 4. 补充元数据
    for idx, doc in enumerate(docs):
        doc.metadata.update({
            "source_type": "pdf",
            "source_file": os.path.basename(pdf_file_path),
            "full_path": pdf_file_path,
            "page_number": idx if not page_numbers else page_numbers[idx],
            "parser": "unstructured",
            "unstructured_mode": UNSTRUCTURED_MODE
        })

    # ========== 新增：过滤复杂元数据（核心修复） ==========
    docs = filter_complex_metadata(docs)
    logger.info(f"已过滤复杂元数据，保留的元数据仅包含简单类型（str/int/float/bool）")

    # 5. 打印解析效果日志
    logger.info(f"\n========== 【{pdf_file_path}】解析结果 ==========")
    logger.info(f"解析总页数：{len(docs)}")
    for page_idx, doc in enumerate(docs):
        text_preview = doc.page_content[:LOG_TEXT_MAX_LENGTH] + "..." if len(doc.page_content) > LOG_TEXT_MAX_LENGTH else doc.page_content
        logger.info(f"\n--- 第 {doc.metadata.get('page_number', page_idx) + 1} 页（索引{page_idx}）---")
        logger.info(f"元数据（已过滤）：{doc.metadata}")
        logger.info(f"文本内容预览：\n{text_preview}\n")

    return docs


def load_all_pdfs_in_directory(
        directory: str = None,
        recursive: bool = False
) -> List[Document]:
    """
    加载指定目录下的所有PDF文件（使用Unstructured解析）
    """
    directory = directory or os.getenv("PDF_DOCUMENTS_DIRECTORY", "./data/pdf_docs")
    if not os.path.isdir(directory):
        raise NotADirectoryError(f"目录不存在：{directory}")

    all_docs = []
    logger.info(f"\n开始扫描目录：{directory}（递归：{recursive}）")

    for root, _, files in os.walk(directory):
        for file in files:
            if file.lower().endswith(".pdf"):
                pdf_path = os.path.join(root, file)
                try:
                    docs = load_pdf_documents(pdf_path)
                    all_docs.extend(docs)
                    logger.info(f"✅ 成功加载并解析PDF：{pdf_path}（{len(docs)}页）")
                except Exception as e:
                    logger.error(f"❌ 加载PDF失败：{pdf_path}，错误：{str(e)}")

        if not recursive:
            break

    # ========== 新增：全局过滤（双重保障） ==========
    all_docs = filter_complex_metadata(all_docs)
    logger.info(f"\n📊 最终加载汇总：共解析 {len(all_docs)} 页PDF内容（已过滤复杂元数据）")
    return all_docs


# 测试代码
if __name__ == "__main__":
    all_pdf_docs = load_all_pdfs_in_directory(recursive=True)