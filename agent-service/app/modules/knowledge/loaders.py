"""文档加载：把原始文件（PDF/Word/PPT/Excel/图片等）解析成 LangChain 的 Document 列表。

这里统一使用 MinerU 的精准解析模式（需要 MINERU_TOKEN）：
它会把文档解析成结构良好的 Markdown，比纯文本抽取（如 pypdf）保留更多语义结构，
后续按 Markdown 标题做结构感知切分的效果也更好。
"""

from pathlib import Path

from langchain_core.documents import Document
from mineru import MinerU

from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)

# MinerU 支持的常见输入格式
SUPPORTED_SUFFIXES = {
    ".pdf", ".doc", ".docx", ".ppt", ".pptx",
    ".xls", ".xlsx", ".html", ".htm",
    ".png", ".jpg", ".jpeg",
}


def load_file(file_path: str | Path, ocr: bool | None = None) -> list[Document]:
    """用 MinerU 解析单个文件，返回 Document 列表。

    Args:
        file_path: 待解析文件的路径。
        ocr: 是否开启 OCR（扫描件/图片型 PDF 需要设为 True）。
    """
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"文件不存在：{path}")
    if not settings.rag.mineru_token:
        raise ValueError("未配置 MINERU_TOKEN，无法使用 MinerU 精准解析，请在 .env 中配置。")

    # Precision 模式：传入 Token
    client = MinerU(settings.rag.mineru_token)
    logger.info(f"正在解析文档：{path.name}（MinerU）")
    result = client.extract(str(path), ocr=ocr)

    markdown = result.markdown or ""
    if not markdown.strip():
        logger.warning(f"文档解析结果为空：{path.name}（err_code={result.err_code}）")
        return []

    # 一个文件对应一个 Document，后续切分时再拆成多个 chunk
    return [
        Document(
            page_content=markdown,
            metadata={"source": path.name, "file_path": str(path)},
        )
    ]


def load_dir(data_dir: str | Path, ocr: bool | None = None) -> list[Document]:
    """解析目录下的所有受支持文档，返回合并后的 Document 列表。"""
    directory = Path(data_dir)
    if not directory.is_dir():
        logger.warning(f"知识库素材目录不存在：{directory}")
        return []

    files = sorted(
        f for f in directory.rglob("*")
        if f.is_file() and f.suffix.lower() in SUPPORTED_SUFFIXES
    )
    if not files:
        logger.warning(f"目录中没有可解析的文档：{directory}")
        return []

    documents: list[Document] = []
    for file in files:
        try:
            documents.extend(load_file(file, ocr=ocr))
        except Exception as e:
            # 单个文件失败不影响整体建库
            logger.error(f"解析失败，已跳过：{file.name} -> {e}")
    logger.info(f"共解析 {len(files)} 个文件，得到 {len(documents)} 个文档对象")
    return documents
