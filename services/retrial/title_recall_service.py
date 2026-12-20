import logging

import jieba
from langchain_core.documents import Document
from torch import cosine_similarity

from config.settings import settings
from process.retrial.state import QueryState
from utils.embedding_utils import generate_embedding
from utils.markdown_utils import MarkDownUtils
from utils.milvus_utils import create_hybrid_search_requests, hybrid_search


def use_title_recall(state:QueryState)->QueryState:
    written_query = _validate_rewritten_query(state)
    title_query_result = _search_by_title(written_query)
    normalized_result = _normalize_result(title_query_result)
    state['title_recall_result'] = normalized_result

    return state
def _validate_rewritten_query(state):
    rewritten_query = state.get('rewrite_query')
    if not rewritten_query:
        logging.error('Rewritten query is empty')
        raise ValueError('Rewritten query is empty')
    return rewritten_query

def _search_by_title(user_query):
        files_metadata = MarkDownUtils.collect_md_metadata(settings.CRAWL_DIR)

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

            calculate_rough_score = calculate_jarcard_chars * 0.5 + calculate_jarcard_words * 0.5
            file['rough_score'] = calculate_rough_score
        rough_top_files = sorted(
            files_metadata,
            key=lambda x: x["rough_score"],
            reverse=True
        )[:50]
        #2.精排
        file_titles = [file['file_title'] for file in rough_top_files if file['file_title']]

        embeddings = generate_embedding([user_query])
        dense_vector = embeddings['dense'][0]
        sparse_vector = embeddings['sparse'][0]

        reqs = create_hybrid_search_requests(
            dense_vector,
            sparse_vector,
            expr='file_title in {}'.format(file_titles),
            limit=10)
        query_result = hybrid_search(
            collection_name=settings.MILVUS_CHUNK_COLLECTION,
            reqs=reqs,
            rerank_weight=(0.5, 0.5),
            norm_score=True,
            limit=5,
            output_fields=[
                'chunk_id', 'file_title', 'subject_name', 'parent_title', 'title', 'part', 'content'
            ]
        )

        return query_result

def _normalize_result(query_result):

    return [
        {
            'chunk_id':item.get('entity').get('chunk_id'),
            'file_title':item.get('entity').get('file_title'),
            'subject_name':item.get('entity').get('subject_name'),
            'parent_title':item.get('entity').get('parent_title'),
            'title':item.get('entity').get('title'),
            'part':item.get('entity').get('part'),
            'content':item.get('entity').get('content'),
            'score':item.get('distance')
        }for item in query_result[0]
    ]
