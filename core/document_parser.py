"""
文档解析器 — 支持 PDF / Word / PPTX / TXT / Markdown
所有解析方法异步执行，避免阻塞事件循环
"""
import os
import asyncio
from typing import List, Optional
from langchain_core.documents import Document as LangChainDoc
from config.settings import settings


class DocumentParser:
    """统一文档解析入口，同步解析器在线程池中执行"""

    @staticmethod
    async def parse(file_path: str) -> List[LangChainDoc]:
        """根据文件扩展名自动选择解析器，异步执行"""
        ext = os.path.splitext(file_path)[1].lower()

        parsers = {
            ".pdf": DocumentParser._parse_pdf,
            ".docx": DocumentParser._parse_docx,
            ".pptx": DocumentParser._parse_pptx,
            ".txt": DocumentParser._parse_txt,
            ".md": DocumentParser._parse_txt,
        }

        if ext not in parsers:
            raise ValueError(f"不支持的文件类型: {ext}")

        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, parsers[ext], file_path)

    @staticmethod
    def _parse_pdf(file_path: str) -> List[LangChainDoc]:
        from langchain_community.document_loaders import PyPDFLoader
        return PyPDFLoader(file_path).load()

    @staticmethod
    def _parse_docx(file_path: str) -> List[LangChainDoc]:
        from langchain_community.document_loaders import Docx2txtLoader
        return Docx2txtLoader(file_path).load()

    @staticmethod
    def _parse_pptx(file_path: str) -> List[LangChainDoc]:
        from langchain_community.document_loaders import UnstructuredPowerPointLoader
        return UnstructuredPowerPointLoader(file_path).load()

    @staticmethod
    def _parse_txt(file_path: str) -> List[LangChainDoc]:
        from langchain_community.document_loaders import TextLoader
        return TextLoader(file_path, encoding="utf-8").load()

    @staticmethod
    async def get_file_preview(file_path: str, max_chars: int = 500) -> str:
        """获取文件内容预览"""
        try:
            docs = await DocumentParser.parse(file_path)
            content = "\n".join([doc.page_content for doc in docs])
            if len(content) > max_chars:
                return content[:max_chars] + "\n...(内容已截断)"
            return content
        except Exception:
            return "(无法预览)"
