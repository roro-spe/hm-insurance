"""文本切分：采用「结构感知 + 递归字符」的混合切分策略。

文档（Day07）的建议：
- MinerU 输出的 Markdown 有严谨结构，优先按 Markdown 标题做结构感知切分，语义完整度高，
  还能记住每个片段所属的章节；
- 结构切分后仍然超长的块，再用递归字符切分二次切分，并把标题路径补回片段内容，
  避免片段脱离上下文后失去指代。
"""

from langchain_core.documents import Document
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

from app.core.config import settings
from app.core.logging import get_logger

logger = get_logger(__name__)

# 切分依据：按 Markdown 的 1~4 级标题切分
HEADERS_TO_SPLIT_ON: list[tuple[str, str]] = [
    ("#", "h1"),
    ("##", "h2"),
    ("###", "h3"),
    ("####", "h4"),
]


def _build_header_path(metadata: dict) -> str:
    """把各级标题拼成「章节路径」，例如：安心保意外险 / 保险责任 / 意外医疗。"""
    return " / ".join(
        str(metadata[key]) for _, key in HEADERS_TO_SPLIT_ON if metadata.get(key)
    )


def split_documents(documents: list[Document]) -> list[Document]:
    """把文档列表切分成知识片段（chunk）。"""
    chunk_size = settings.rag.chunk_size
    chunk_overlap = settings.rag.chunk_overlap

    md_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=HEADERS_TO_SPLIT_ON,
        strip_headers=True,  # 标题从正文剥离，但会写进 metadata，随后我们补回内容
    )
    # 中文文档要补中文标点作为分隔符，否则一条条款可能被从中间截断
    char_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "。", "；", "！", "？", "，", " ", ""],
    )

    chunks: list[Document] = []
    for doc in documents:
        sections = md_splitter.split_text(doc.page_content)
        for section in sections:
            # 合并来源信息 + 章节标题，形成该片段的完整 metadata
            merged = {**doc.metadata, **section.metadata}
            header_path = _build_header_path(merged)

            content = section.page_content.strip()
            # 把章节路径补回正文，检索时片段不会失去上下文
            if header_path:
                content = f"[{header_path}]\n{content}"
            section.page_content = content
            section.metadata = {**merged, "header_path": header_path}

            if len(section.page_content) <= chunk_size:
                chunks.append(section)
            else:
                # 超长章节再做递归切分，继承已有 metadata
                chunks.extend(char_splitter.split_documents([section]))

    logger.info(f"切分完成：{len(documents)} 个文档 -> {len(chunks)} 个知识片段")
    return chunks
