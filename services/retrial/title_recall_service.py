import logging

from process.retrial.state import QueryState
from utils.markdown_utils import MarkDownUtils


def use_title_recall(state:QueryState)->QueryState:
    written_query = _validate_rewritten_query(state)
    _search_from_title(written_query)

def _validate_rewritten_query(state):
    rewritten_query = state.get('rewrite_query')
    if not rewritten_query:
        logging.error('Rewritten query is empty')
        raise ValueError('Rewritten query is empty')
    return rewritten_query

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