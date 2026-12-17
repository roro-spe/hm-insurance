from pathlib import Path
from uuid import uuid4

from langchain.chat_models import init_chat_model
from langchain_core.documents import Document
from langchain_milvus import Milvus
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)
from mineru import MinerU

from app.core.config import settings
from app.infra.database import AsyncSessionFactory
from app.modules.product.models import Product
from app.rag.models import ParentChunk
from app.rag.repository import ParentChunkRepository
from app.core.logging import get_logger
logger = get_logger(__name__)


MARKDOWN_OPTIMIZATION_PROMPT = """
下面这份 Markdown 文档是从保险条款 PDF 解析得来，由于 PDF 中的各个小节是以表格形式存在，所以解析时出现错乱。你分析内容，帮我转为格式正确的 Markdown，特别是标题编号要正确。
- 标题层级按条款编号的段数决定：`1.` 用 `#`，`1.1` 用 `##`，`1.1.1` 用 `###`，`1.1.1.1` 用 `####`；编号超过 4 段的（如 1.1.1.1.1）不再作为标题，改为加粗文本。
- 标题文字里必须原样保留条款编号，例如输出 `# 1. 我们保什么`、`## 1.1 基本保险金额`，不要把编号从标题里删掉。
- 目录、阅读指引、页眉页脚等正文开始之前的内容不要输出。
- 输出结果只包含 Markdown 正文，不要解释或代码围栏。
- 不要修改保险条款原文，不要改写、不要总结、不要增删内容。
""".strip()


class RAGPipeline:

    def __init__(self, vector_store: Milvus) -> None:
        self._vector_store = vector_store

        # 1.初始化文档解析工具
        self._mineru = MinerU(settings.rag.mineru_token)

        self._model = init_chat_model(
            settings.llm.chat_model,
            model_provider="deepseek",
            api_key=settings.llm.api_key,
            extra_body={"thinking": {"type": "disabled"}},
            # 只整理结构、不许改写条款，temperature 必须为 0
            temperature=0,
            # 条款全文约 7~8 万字符（输出约 4 万 token），给小了会被静默截断，导致知识库残缺
            max_tokens=65536,
        )

        # 2.初始化文档切分工具
        # 2.1.父块切分器：只按 h1/h2 切，让一个「小节」成为一个父块，保住语义完整。
        #     不要切成 h1~h4 四层 —— 保险条款的编号正好是 1 / 1.1 / 1.1.1 / 1.1.1.1 四段，
        #     按四层切会让绝大多数父块只有一两百字符，和子块差不多大，父子块就形同虚设了。
        self._markdown_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[
                ("#", "h1"),
                ("##", "h2"),
            ],
            strip_headers=True,
        )
        # 2.2.父块过大时按 h3 边界再细分的切分器（此时 h3 标题还留在正文里）
        self._parent_sub_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[
                ("###", "h3"),
            ],
            strip_headers=True,
        )
        # 2.3.子块切分器：把父块再切成小块，用于向量检索
        self._child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            separators=["\n\n", "\n", "。", "；", ";", "，", ","],
            keep_separator="end",
        )
        logger.info("RAG Pipeline 初始化完成✅️")

    async def ingest(self, product: Product) -> None:
        # 1.解析并优化保险条款
        markdown = self._parse_and_optimize(product.clause_name)

        # 2.切分父块和子块
        parent_chunks, child_chunks = self._chunk(markdown, product)

        # 3.子块存入Milvus
        self._save_child_chunks(product.id, child_chunks)

        # 4.父块存入PostgreSQL
        await self._save_parent_chunks(product.id, parent_chunks)

    def _parse_and_optimize(self, clause_name: str) -> str:
        # 1.使用MinerU解析PDF
        file_path = settings.rag.data_path / clause_name
        result = self._mineru.extract(str(file_path))
        if result.state != "done" or not result.markdown:
            raise RuntimeError(
                f"MinerU 解析失败：clause_name={clause_name}，"
                f"state={result.state}，error={result.error}"
            )

        # 2.使用大模型优化Markdown
        response = self._model.invoke(
            [
                {"role": "system", "content": MARKDOWN_OPTIMIZATION_PROMPT},
                {"role": "user", "content": result.markdown},
            ]
        )
        # 兜底：输出被截断时宁可报错，也不要往知识库里写入残缺内容
        if (response.response_metadata or {}).get("finish_reason") == "length":
            raise RuntimeError(
                f"Markdown 优化被截断（max_tokens 不足）：clause_name={clause_name}，"
                f"输入 {len(result.markdown)} 字符，输出仅 {len(response.content)} 字符"
            )
        return response.content

    def _build_parent_sections(self, markdown: str) -> list[Document]:
        """切出父块小节：先按 h1/h2 结构切，过大的再按 h3 边界细分。

        按 h1+h2 切出来的父块大小很不一样：普通小节一两百字符，
        而「8.1 重度疾病」这种挂着一百多个三级小节的能到 2 万多字符。
        巨型父块被召回时会挤爆上下文，所以超过 parent_max_chars 的父块
        要在 h3 边界上再切一刀，并把相邻的小节合并到不超过上限为止。
        """
        sections = self._markdown_splitter.split_text(markdown)
        limit = settings.rag.parent_max_chars
        if limit <= 0:
            return sections

        result: list[Document] = []
        for section in sections:
            content = section.page_content
            parent_path = list(section.metadata.values())
            if len(content) <= limit:
                result.append(section)
                continue

            # h3 标题此时还留在正文里，可以据此再切
            sub_sections = self._parent_sub_splitter.split_text(content)
            if len(sub_sections) <= 1:
                result.append(section)  # 没有 h3 可切，只能原样保留
                continue

            # 相邻的 h3 小节贪心合并，直到再加一块就超过上限
            group: list[Document] = []
            size = 0
            for sub in sub_sections:
                piece = sub.page_content
                if group and size + len(piece) > limit:
                    result.append(self._merge_sub_sections(group, parent_path))
                    group, size = [], 0
                group.append(sub)
                size += len(piece)
            if group:
                result.append(self._merge_sub_sections(group, parent_path))
        return result

    @staticmethod
    def _merge_sub_sections(group: list[Document], parent_path: list[str]) -> Document:
        """把若干 h3 小节拼成一个父块，章节路径记为「父级路径 + 首个子节标题」。"""
        sub_path = list(group[0].metadata.values())
        path = parent_path + sub_path
        metadata = {f"h{i}": value for i, value in enumerate(path, start=1)}
        return Document(
            page_content="\n\n".join(sub.page_content for sub in group),
            metadata=metadata,
        )

    def _chunk(
        self,
        markdown: str,
        product: Product,
    ) -> tuple[list[ParentChunk], list[Document]]:
        # 1.按照Markdown标题切分父块
        sections = self._build_parent_sections(markdown)
        parent_chunks: list[ParentChunk] = []
        child_chunks: list[Document] = []

        # 2.遍历父块，继续切分子块
        for section in sections:
            section_path = list(section.metadata.values())
            parent = ParentChunk(
                id=uuid4(),
                product_id=product.id,
                clause_name=product.clause_name,
                section_path=section_path,
                content=section.page_content,
            )
            parent_chunks.append(parent)

            # 子块通过parent_id关联父块
            section.metadata = {
                "product_id": product.id,
                "parent_id": str(parent.id),
            }
            children = self._child_splitter.split_documents([section])

            # 把章节路径拼接到子块正文中，补充语义上下文
            section_header = "\n".join(section_path) + "\n"
            for child in children:
                child.page_content = section_header + child.page_content
            child_chunks.extend(children)

        return parent_chunks, child_chunks

    def _save_child_chunks(
        self,
        product_id: int,
        child_chunks: list[Document],
    ) -> None:
        # Collection存在时，先删除该产品的旧子块
        if self._vector_store.client.has_collection(
            self._vector_store.collection_name
        ):
            self._vector_store.delete(expr=f"product_id == {product_id}")
        # 再新增子块
        self._vector_store.add_documents(child_chunks)

    async def _save_parent_chunks(
        self,
        product_id: int,
        parent_chunks: list[ParentChunk],
    ) -> None:
        async with AsyncSessionFactory() as session:
            async with session.begin():
                repository = ParentChunkRepository(session)
                # 删除旧父块
                await repository.delete_by_product_id(product_id)
                # 添加新父块
                repository.add_all(parent_chunks)

    def close(self):
        """关闭mineru连接"""

        self._mineru.close()
