"""
向量存储管理 — 基于 Qdrant
封装文档分块、向量化、入库、检索全流程
"""
import re
import os
import math
import logging
import uuid
from typing import List, Optional, Dict, Tuple
from collections import Counter
from langchain_core.documents import Document as LangChainDoc
from langchain_qdrant import QdrantVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, Filter, FieldCondition,
    MatchText, MatchValue, PayloadSchemaType, PointStruct,
)
from config.settings import settings
from core.llm_factory import create_embeddings, OllamaEmbeddings

logger = logging.getLogger(__name__)

# 自定义 IDF 文件路径
CUSTOM_IDF_DIR = "./data"
CUSTOM_IDF_FILE = os.path.join(CUSTOM_IDF_DIR, "custom_idf.txt")

# 关键词提取用停用词表
_STOP_WORDS = {
    "的", "了", "在", "是", "我", "有", "和", "就", "不", "人", "都", "一",
    "上", "也", "很", "到", "说", "要", "去", "你", "会", "着", "没有",
    "看", "好", "自己", "这", "他", "她", "它", "们", "那", "些",
    "什么", "怎么", "如何", "为什么", "哪个", "哪里", "多少",
    "可以", "能", "应该", "需要", "想", "知道", "告诉", "帮", "帮忙",
    "请", "请问", "一下", "吗", "呢", "吧", "啊", "哦", "嗯", "呀",
    "the", "a", "an", "is", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will",
    "would", "could", "should", "may", "might", "can", "shall",
    "to", "of", "in", "for", "on", "with", "at", "by", "from",
    "and", "or", "but", "not", "so", "if", "as", "than", "that",
    "this", "these", "those", "it", "its", "we", "you", "he", "she",
    "they", "me", "him", "her", "us", "them", "my", "your", "his",
    "about", "just", "very", "really", "also", "then", "now",
    "what", "which", "who", "whom", "whose", "where", "when",
    "why", "how", "please",
}


def _make_uuid(doc_id: int, chunk_idx: int) -> str:
    """生成确定性 UUID，用于 Qdrant 本地模式"""
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"doc_{doc_id}_chunk_{chunk_idx}"))


class VectorStoreManager:
    """Qdrant 向量数据库管理器"""

    def __init__(self):
        self._embeddings: OllamaEmbeddings = create_embeddings()
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.RAG_CHUNK_SIZE,
            chunk_overlap=settings.RAG_CHUNK_OVERLAP,
            separators=["\n\n", "\n", "。", ".", "！", "？", " ", ""],
            length_function=len,
        )
        # 直接使用本地文件模式（避免远程连接超时导致启动失败）
        try:
            self._client = QdrantClient(path=settings.QDRANT_PATH)
            logger.info("Qdrant using local path: %s", settings.QDRANT_PATH)
        except Exception as e:
            # 本地模式失败时才尝试网络模式
            logger.warning("Qdrant local path failed, trying network mode: %s", e)
            self._client = QdrantClient(
                host=settings.QDRANT_HOST, port=settings.QDRANT_PORT, timeout=5
            )
            logger.info("Qdrant connected via network: %s:%d", settings.QDRANT_HOST, settings.QDRANT_PORT)
        self._ensure_collection()

        self._store = QdrantVectorStore(
            client=self._client,
            collection_name=settings.QDRANT_COLLECTION_NAME,
            embedding=self._embeddings,
        )
        
        # 构建自定义 IDF（领域特化）
        self._build_custom_idf()

    def _ensure_collection(self):
        """确保 collection 存在，不存在则创建"""
        collections = [c.name for c in self._client.get_collections().collections]
        if settings.QDRANT_COLLECTION_NAME not in collections:
            self._client.create_collection(
                collection_name=settings.QDRANT_COLLECTION_NAME,
                vectors_config=VectorParams(
                    size=settings.EMBEDDING_DIMENSION,
                    distance=Distance.COSINE,
                ),
            )
            # 为全文搜索创建 payload 索引
            self._client.create_payload_index(
                collection_name=settings.QDRANT_COLLECTION_NAME,
                field_name="_content",
                field_schema=PayloadSchemaType.TEXT,
            )

    def _build_custom_idf(self, force: bool = False):
        """从 Qdrant 中所有文档构建自定义 IDF，保存到文件并加载到 jieba"""
        try:
            # 确保 data 目录存在
            os.makedirs(CUSTOM_IDF_DIR, exist_ok=True)
            
            # 如果已有自定义 IDF 文件且未强制重建，直接加载
            if os.path.exists(CUSTOM_IDF_FILE) and not force:
                self._load_custom_idf()
                return
            
            # 从 Qdrant 获取所有文档内容
            total_docs = 0
            doc_freq: Counter = Counter()
            
            # 分批获取所有点
            offset = None
            while True:
                results = self._client.scroll(
                    collection_name=settings.QDRANT_COLLECTION_NAME,
                    limit=100,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )
                points, next_offset = results
                if not points:
                    break
                
                for point in points:
                    if point.payload and "_content" in point.payload:
                        content = point.payload["_content"]
                        # 使用 jieba 分词
                        try:
                            import jieba.analyse
                            # 使用默认 IDF 进行分词
                            words = set(jieba.cut(content))
                            for word in words:
                                if len(word) >= 2 and word not in _STOP_WORDS:
                                    doc_freq[word] += 1
                            total_docs += 1
                        except Exception:
                            pass
                
                if next_offset is None:
                    break
                offset = next_offset
            
            if total_docs == 0:
                logger.info("No documents found, skipping custom IDF build")
                return
            
            # 计算 IDF 值：log(N / (df + 1))
            idf_dict = {}
            for word, freq in doc_freq.items():
                idf_dict[word] = math.log(total_docs / (freq + 1)) + 1  # 平滑
            
            # 保存到文件（jieba 格式：词语 IDF值）
            with open(CUSTOM_IDF_FILE, 'w', encoding='utf-8') as f:
                for word, idf in sorted(idf_dict.items(), key=lambda x: x[1], reverse=True):
                    f.write(f"{word} {idf}\n")
            
            logger.info("Built custom IDF: %d words from %d documents", len(idf_dict), total_docs)
            
            # 加载到 jieba
            self._load_custom_idf()
            
        except Exception as e:
            logger.warning("Failed to build custom IDF: %s", e)

    def _load_custom_idf(self):
        """加载自定义 IDF 到 jieba"""
        try:
            import jieba.analyse
            jieba.analyse.set_idf_path(CUSTOM_IDF_FILE)
            logger.info("Loaded custom IDF from %s", CUSTOM_IDF_FILE)
        except Exception as e:
            logger.warning("Failed to load custom IDF: %s", e)

    # ==================== 写入 ====================

    def add_documents(
        self,
        documents: List[LangChainDoc],
        document_id: int,
        filename: str,
    ) -> tuple[int, List[LangChainDoc]]:
        """
        将文档分块并写入向量库，使用批量并行嵌入
        返回 (chunk_count, actual_chunks) — actual_chunks 是分块后的真实切片
        """
        chunks = self._splitter.split_documents(documents)

        if not chunks:
            return 0, []

        texts = []
        ids = []
        payloads = []
        for i, chunk in enumerate(chunks):
            chunk.metadata.update({
                "document_id": document_id,
                "filename": filename,
                "chunk_index": i,
                "source_type": "enterprise_document",
            })
            texts.append(chunk.page_content)
            ids.append(_make_uuid(document_id, i))
            payloads.append(chunk.metadata)

        vectors = self._embeddings.embed_batch(texts)

        self._client.upsert(
            collection_name=settings.QDRANT_COLLECTION_NAME,
            points=[
                PointStruct(
                    id=pid,
                    vector=vec,
                    payload={**payload, "_content": text},
                )
                for pid, vec, text, payload in zip(ids, vectors, texts, payloads)
            ],
        )
        return len(chunks), chunks

    def add_chunks(
        self,
        chunks: List[LangChainDoc],
        ids: List[str],
    ) -> None:
        """直接写入已分块的文档，使用批量嵌入"""
        if not chunks:
            return
        texts = [doc.page_content for doc in chunks]
        vectors = self._embeddings.embed_batch(texts)

        points = []
        for doc, pid, vec in zip(chunks, ids, vectors):
            points.append(PointStruct(
                id=pid,
                vector=vec,
                payload={**doc.metadata, "_content": doc.page_content},
            ))
        self._client.upsert(
            collection_name=settings.QDRANT_COLLECTION_NAME,
            points=points,
        )

    # ==================== 检索 ====================

    def similarity_search(
        self,
        query: str,
        top_k: int = None,
        threshold: float = None,
    ) -> List[LangChainDoc]:
        """向量相似度检索"""
        top_k = top_k or settings.RAG_TOP_K
        threshold = threshold or settings.RAG_SIMILARITY_THRESHOLD

        results = self._store.similarity_search_with_score(query, k=top_k)

        filtered = []
        for doc, score in results:
            if score >= threshold:
                doc.metadata["similarity_score"] = round(score, 4)
                filtered.append(doc)

        return filtered

    RRF_K: int = 60  # RRF 平滑常数，经典取值

    def hybrid_search(
        self,
        query: str,
        top_k: int = None,
    ) -> List[LangChainDoc]:
        """混合检索：向量语义 + jieba TF-IDF 关键词 + 全文检索，三路 RRF 融合"""
        top_k = top_k or settings.RAG_TOP_K
        recall_size = top_k * 2

        rrf_scores: dict = {}   # dedup_key → RRF 累加分数
        docs_map: dict = {}     # dedup_key → LangChainDoc

        # 1. 向量检索（召回 top_k×2，低于阈值的在融合前剔除）
        vector_results = self._client.search(
            collection_name=settings.QDRANT_COLLECTION_NAME,
            query_vector=self._embeddings.embed_query(query),
            limit=recall_size,
            with_payload=True,
        )
        for rank, hit in enumerate(vector_results):
            if hit.score < settings.RAG_SIMILARITY_THRESHOLD:
                continue
            payload = dict(hit.payload or {})
            doc = LangChainDoc(
                page_content=payload.pop("_content", ""),
                metadata=payload,
            )
            doc.metadata["similarity_score"] = round(hit.score, 4)
            dedup_key = (payload.get('document_id', ''), payload.get('chunk_index', ''))
            rrf = 1.0 / (self.RRF_K + rank + 1)
            rrf_scores[dedup_key] = rrf
            docs_map[dedup_key] = doc

        # 2. jieba TF-IDF 关键词检索（带权重的多路 MatchText 聚合打分）
        keyword_results = self._keyword_retrieve(query, recall_size)
        for rank, doc in enumerate(keyword_results):
            dedup_key = (doc.metadata.get('document_id', ''), doc.metadata.get('chunk_index', ''))
            rrf = 1.0 / (self.RRF_K + rank + 1)
            if dedup_key in rrf_scores:
                rrf_scores[dedup_key] += rrf
            else:
                rrf_scores[dedup_key] = rrf
                doc.metadata["similarity_score"] = self._compute_keyword_match_score(query, doc.page_content)
                docs_map[dedup_key] = doc

        # 3. 原始 query 全文检索（直接 MatchText）
        raw_query_results = self._text_search(query, recall_size)
        for rank, doc in enumerate(raw_query_results):
            dedup_key = (doc.metadata.get('document_id', ''), doc.metadata.get('chunk_index', ''))
            rrf = 1.0 / (self.RRF_K + rank + 1)
            if dedup_key in rrf_scores:
                rrf_scores[dedup_key] += rrf
            else:
                rrf_scores[dedup_key] = rrf
                doc.metadata["similarity_score"] = self._compute_keyword_match_score(query, doc.page_content)
                docs_map[dedup_key] = doc

        # 4. 按 RRF 分数降序排列，取 top_k
        sorted_keys = sorted(rrf_scores, key=rrf_scores.get, reverse=True)

        results = []
        for key in sorted_keys[:top_k]:
            doc = docs_map[key]
            doc.metadata["_rrf_score"] = round(rrf_scores[key], 4)
            results.append(doc)

        return results

    def _extract_keywords_with_weights(self, query: str, max_keywords: int = 10) -> List[tuple]:
        """使用 jieba TF-IDF 提取带权重的关键词列表，返回 [(keyword, weight), ...]"""
        try:
            import jieba.analyse
            keywords_with_weights = jieba.analyse.extract_tags(query, topK=max_keywords, withWeight=True)
            if keywords_with_weights:
                return keywords_with_weights
            return [(query, 1.0)]
        except Exception:
            # jieba 不可用时回退到正则切词，权重统一为 1.0
            tokens = re.split(r'[，。！？；：、\s.,!?;:\s]+', query.strip())
            keywords = []
            for token in tokens:
                token = token.strip()
                if not token or len(token) < 2:
                    continue
                if token.lower() in _STOP_WORDS:
                    continue
                if token.isdigit():
                    continue
                keywords.append((token, 1.0))
            return keywords[:max_keywords] if keywords else [(query, 1.0)]

    def _keyword_retrieve(self, query: str, top_k: int) -> List[LangChainDoc]:
        """用 TF-IDF 权重对关键词做多路 MatchText 聚合打分"""
        keywords_with_weights = self._extract_keywords_with_weights(query, max_keywords=5)
        
        # 每个关键词单独做 MatchText 检索，加权聚合
        doc_scores: dict = {}  # dedup_key → (score, doc)
        
        for keyword, weight in keywords_with_weights:
            if not keyword.strip():
                continue
            try:
                hits = self._client.query_points(
                    collection_name=settings.QDRANT_COLLECTION_NAME,
                    query_filter=Filter(
                        must=[FieldCondition(key="_content", match=MatchText(text=keyword))]
                    ),
                    limit=top_k,
                    with_payload=True,
                ).points
                
                for hit in hits:
                    if hit.payload:
                        payload = dict(hit.payload)
                        content = payload.pop("_content", "")
                        dedup_key = (payload.get('document_id', ''), payload.get('chunk_index', ''))
                        
                        # 加权分数：hit.score * weight
                        weighted_score = hit.score * weight
                        
                        if dedup_key in doc_scores:
                            doc_scores[dedup_key] = (doc_scores[dedup_key][0] + weighted_score, doc_scores[dedup_key][1])
                        else:
                            doc = LangChainDoc(page_content=content, metadata=payload)
                            doc_scores[dedup_key] = (weighted_score, doc)
            except Exception as e:
                logger.warning("Keyword search failed for '%s': %s", keyword, e)
        
        # 按加权分数排序，取 top_k
        sorted_items = sorted(doc_scores.values(), key=lambda x: x[0], reverse=True)
        return [doc for _, doc in sorted_items[:top_k]]

    @staticmethod
    def _compute_keyword_match_score(query: str, content: str) -> float:
        """计算 query 关键词与文档内容的匹配度 (0~1)"""
        tokens = set(re.split(r'[，。！？；：、\s.,!?;:\s]+', query.strip().lower()))
        tokens = {t for t in tokens if len(t) >= 2}
        if not tokens:
            return 0.0
        content_lower = content.lower()
        matched = sum(1 for t in tokens if t in content_lower)
        return round(matched / len(tokens), 4)

    def _text_search(self, query: str, top_k: int) -> List[LangChainDoc]:
        """全文检索：使用 query_points 利用 payload 索引进行文本匹配"""
        if not query.strip():
            return []

        results = []
        seen = set()
        try:
            hits = self._client.query_points(
                collection_name=settings.QDRANT_COLLECTION_NAME,
                query_filter=Filter(
                    must=[FieldCondition(key="_content", match=MatchText(text=query))]
                ),
                limit=top_k,
                with_payload=True,
            ).points
            for hit in hits:
                if hit.id not in seen and hit.payload:
                    seen.add(hit.id)
                    payload = dict(hit.payload)
                    content = payload.pop("_content", "")
                    results.append(LangChainDoc(page_content=content, metadata=payload))
        except Exception as e:
            logger.warning("Keyword text search failed: %s", e)

        return results

    # ==================== 维护 ====================

    def delete_by_document_id(self, document_id: int) -> None:
        """根据文档 ID 删除对应向量"""
        try:
            self._client.delete(
                collection_name=settings.QDRANT_COLLECTION_NAME,
                points_selector=Filter(
                    must=[FieldCondition(key="document_id", match=MatchValue(value=document_id))]
                ),
            )
        except Exception as e:
            raise RuntimeError(f"删除向量失败: {e}")

    def delete_collection(self) -> None:
        """删除整个 collection（谨慎使用）"""
        try:
            self._client.delete_collection(settings.QDRANT_COLLECTION_NAME)
        except Exception as e:
            raise RuntimeError(f"删除 collection 失败: {e}")
        self._ensure_collection()
        self._store = QdrantVectorStore(
            client=self._client,
            collection_name=settings.QDRANT_COLLECTION_NAME,
            embedding=self._embeddings,
        )

    def get_collection_stats(self) -> dict:
        """获取 collection 统计信息"""
        info = self._client.get_collection(settings.QDRANT_COLLECTION_NAME)
        return {
            "collection_name": settings.QDRANT_COLLECTION_NAME,
            "total_vectors": info.points_count,
        }

    @property
    def store(self) -> QdrantVectorStore:
        return self._store

    @property
    def client(self) -> QdrantClient:
        return self._client
