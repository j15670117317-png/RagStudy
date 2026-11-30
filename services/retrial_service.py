import os
from typing import List

import jieba
import requests
from langchain_core.documents import Document
from sklearn.metrics.pairwise import cosine_similarity

from config.settings import settings
from repositories.vector_store_repositories import Vector_Store_Repository
from services.ingestion.ingestion_processor import CHUNK_SPLITTER
from utils.markdown_utils import MarkDownUtils
from utils.retrieval_cache import EmbeddingLRU, RetrievalCache


class RetrialService:
    def __init__(self,
                 use_diversity: bool = True,
                 use_cache: bool = True,
                 l1_cache_max:int = 10,
                 l2_cache_max:int = 20):
        self.vectors_store = Vector_Store_Repository()
        self.rough_weight_chars = 0.3
        self.rough_weight_words = 0.7
        self.rough_weight=0.4
        self.fine_weight = 0.6
        # 拒答阈值（评测标定：无答案问题 top-1 相似度 max 0.480，有答案问题 min 0.607）
        self.rejection_similarity_threshold = 0.55
        self.rerank_model = settings.RERANK_MODEL
        # 同文档相邻 chunk 与本文档最高分的最小比例，低于则不再重复入选
        self.diversity_sibling_ratio = 0.95
        # 文档级多样性（热插拔开关，默认开启）
        self.use_diversity = use_diversity
        #l1缓存
        self._lru_cache = EmbeddingLRU(l1_cache_max, self.vectors_store.embedding_function.embed_query)
        #l2缓存
        self._result_cache = RetrievalCache(l2_cache_max, 1024) if use_cache else None
    def retrial(self,user_query:str):
        query = ""
        if self._result_cache:
            query = self._lru_cache(user_query)
            docs = self._result_cache.get(query)
            if docs is not None:
                return docs
        #1. 向量数据库检索
        based_vector_retrial = self._search_from_vector(user_query)
        #2. 标题关键字匹配
        based_title_retrial = self._search_from_title(user_query)
        based_vector_retrial.extend(based_title_retrial)
        total_documents = based_vector_retrial
        #3. 合并多路召回
        unique_documents = self._union_vector_title(total_documents)
        #3.5 精排：rerank 模型重新打分（失败自动降级为原相似度排序）
        self._apply_rerank(user_query, unique_documents)
        #4. 重排序
        ranked_documents = self._ranking_union_documents(unique_documents)
        #5. 拒答判断：top-1 相似度低于阈值，视为知识库无相关答案
        if ranked_documents and ranked_documents[0].metadata.get('pre_rerank_score', 0.0) < self.rejection_similarity_threshold:
            ranked_documents = []
        if self._result_cache:
            self._result_cache.put(query, ranked_documents)
        return ranked_documents
    def _search_from_vector(self,user_query:str)->List[Document]:
        # 保持与原实现完全一致的 sklearn 余弦相似度评分（不依赖 Chroma 的 relevance score，
        # 后者会随集合空间 l2/cosine 变化），只把逐条 embedding 改为批量
        embedding_user_query = self._lru_cache(user_query)
        results = self.vectors_store.chroma_collection.similarity_search_by_vector(
            embedding=embedding_user_query, k=10
        )
        embedding_documents = self.vectors_store.embedding_function.embed_documents(
            [doc.page_content for doc in results]
        )
        scores = cosine_similarity(embedding_documents, [embedding_user_query])[:, 0]
        documents = []
        for doc, score in zip(results, scores):
            doc.metadata['similarity_score'] = float(score)
            documents.append(doc)
        return documents

    def _search_from_title(self, user_query):
        files_metadata = MarkDownUtils.collect_md_metadata(settings.CRAWL_OUTPUT_DIR)

        #1.粗排
        split_chars_query = set(user_query)
        split_word_query = set(jieba.lcut(user_query))
        for file in files_metadata:
            # 按字符切分
            cur_title = file['title']
            split_chars_title = set(cur_title)
            calculate_jarcard_chars = len(split_chars_query & split_chars_title) / len(split_chars_query | split_chars_title)
            # 按词项切分
            split_word_title = set(jieba.lcut(cur_title))
            calculate_jarcard_words = len(split_word_query & split_word_title) / len(split_word_query | split_word_title)

            calculate_rough_score = calculate_jarcard_chars * self.rough_weight_chars + calculate_jarcard_words * self.rough_weight_words
            file['rough_score'] = calculate_rough_score
        rough_top_files = sorted(
            files_metadata,
            key=lambda x: x["rough_score"],
            reverse=True
        )[:50]
        #2.精排
        embedding_user_query = self._lru_cache(user_query)
        documents = []
        for file in rough_top_files:
            with open(file['path'],'r') as f:
                content = f.read()
            document = Document(
                page_content=content,
                metadata={
                    'title': file['title'],
                    'path': file['path'],
                    'rough_score': file['rough_score'],
                    'document_id': file['document_id']
                }
            )
            if len(document.page_content)<1500:
                document.metadata["chunk_ids"] = (
                    f"{document.metadata['document_id']}_000"
                )
                process_documents = [document]

            else:
                process_documents = CHUNK_SPLITTER.split_documents([document])
                for i,doc in enumerate(process_documents):
                    doc.page_content = f"标题:{file['title']},内容:{doc.page_content}"
                    doc.metadata["chunk_ids"] = (
                        f"{doc.metadata['document_id']}_{i:03d}"
                    )
            documents.extend(process_documents)

        # 批量计算相似度（每批16条），替代原来的逐条 embedding 调用
        for start in range(0, len(documents), 16):
            batch = documents[start:start + 16]
            embedding_documents = self.vectors_store.embedding_function.embed_documents(
                [doc.page_content for doc in batch]
            )
            batch_similarity = cosine_similarity(embedding_documents, [embedding_user_query])[:, 0]
            for doc, score in zip(batch, batch_similarity):
                doc.metadata['similarity_score'] = float(score)

        for doc in documents:
            doc.metadata['final_score'] = doc.metadata['rough_score'] * self.rough_weight+ doc.metadata['similarity_score'] * self.fine_weight
        documents = sorted(documents,key=lambda x:x.metadata['final_score'],reverse=True)[:5]
        return documents
    def _union_vector_title(self, total_documents:List[Document]):
        unique_documents = []
        deduplicated = set()
        for doc in total_documents:
            key = doc.metadata.get('chunk_ids','未知')
            if key not in deduplicated:
                deduplicated.add(key)
                unique_documents.append(doc)

        return unique_documents
    def _apply_rerank(self, user_query: str, documents: List[Document]) -> None:
        """调用 rerank 模型重新打分，覆盖 similarity_score；失败时保留原分数。"""
        if not documents:
            return
        try:
            response = requests.post(
                f"{settings.BASE_URL.rstrip('/')}/rerank",
                headers={"Authorization": f"Bearer {settings.API_KEY}"},
                json={
                    "model": self.rerank_model,
                    "query": user_query,
                    "documents": [doc.page_content for doc in documents],
                },
                timeout=5,
            )
            scores = {
                item["index"]: item["relevance_score"]
                for item in response.json()["results"]
            }
        except Exception:
            return
        for index, doc in enumerate(documents):
            if index in scores:
                doc.metadata["pre_rerank_score"] = doc.metadata.get("similarity_score", 0.0)
                doc.metadata["similarity_score"] = float(scores[index])
    def _ranking_union_documents(self, unique_documents):
        ordered = sorted(
            unique_documents,
            key=lambda x: x.metadata.get('similarity_score', 0.0),
            reverse=True,
        )
        if not self.use_diversity:
            return ordered[:3]
        # 文档级多样性：按相似度从高到低选取；同一文档的相邻 chunk 只有与该文档
        # 最高分接近（≥0.95×）时才允许重复入选，避免低相关 chunk 挤占其他文档名额
        ranked_documents = []
        doc_top_score = {}
        for doc in ordered:
            if len(ranked_documents) >= 3:
                break
            doc_id = doc.metadata.get('document_id', '未知')
            score = doc.metadata.get('similarity_score', 0.0)
            if doc_id in doc_top_score and score < self.diversity_sibling_ratio * doc_top_score[doc_id]:
                continue
            ranked_documents.append(doc)
            if doc_id not in doc_top_score:
                doc_top_score[doc_id] = score
        return ranked_documents

    def retrial_with_trace(self, user_query: str, use_rerank: bool = True):

        # 1. 向量数据库检索
        based_vector_retrial = self._search_from_vector(user_query)
        # 2. 标题关键字匹配
        based_title_retrial = self._search_from_title(user_query)
        total_documents = based_vector_retrial + based_title_retrial
        # 3. 合并多路召回
        unique_documents = self._union_vector_title(total_documents)
        # 3.5 精排（评测时 use_rerank=True 对比生产路径）
        if use_rerank:
            self._apply_rerank(user_query, unique_documents)
        # 4. 重排序
        ranked_documents = self._ranking_union_documents(unique_documents)

        return {
            "vector_results": based_vector_retrial,
            "title_results": based_title_retrial,
            "merged_results": total_documents,
            "final_results": ranked_documents
        }

if __name__ == "__main__":
    service = RetrialService()
    result = service.retrial("联想手机K900常见问题汇总有哪些")
    print(result)