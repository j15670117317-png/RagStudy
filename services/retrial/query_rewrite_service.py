import logging
from typing import Tuple

from langchain_core.output_parsers import JsonOutputParser
from config.settings import settings
from model.model_provider import model_provider
from process.retrial.state import QueryState
from repositories.mongdb_store_repository import MongoDBStoreRepository
from schemas.ChatMessageSchema import ChatMessageSchema
from utils.embedding_utils import generate_embedding
from utils.load_prompt import load_prompt
from utils.milvus_utils import create_hybrid_search_requests, hybrid_search

mongoDB = MongoDBStoreRepository()

def query_rewrite(state:QueryState)->QueryState:
    session_id,user_query = _validate_subject_data(state)
    recent_message = _return_recent_message(session_id)
    result_dict = _extract_subject_and_rewritten_query(user_query,recent_message)
    confidence_list = {}
    if result_dict.get('subject_names'):
        milvus_subject_result = _query_milvus_subject(result_dict.get('subject_names'))
        confidence_list = _confirmed_judge(milvus_subject_result)
    _write_into_state(confidence_list,state,result_dict.get('rewritten_query'))
    mongoDB.save_chat_message(message=ChatMessageSchema(
        session_id=session_id,
        role='user',
        text=user_query,
        subject_names=result_dict.get('subject_names'),
        rewrite_query=result_dict.get('rewritten_query')
    ))
    return state

def _validate_subject_data(state:QueryState)->Tuple[str,str]:
    session_id = state.get('session_id')
    user_query = state.get('user_query')

    if not user_query:
        logging.error('user query is missing,can not continue')
        raise ValueError('user query is missing,can not continue')

    if not session_id:
        logging.error('session_id is missing,can not continue')
        raise ValueError('session_id is missing,can not continue')

    return session_id,user_query

def _return_recent_message(session_id):
    recent_message = mongoDB.get_recent_chat_message(session_id,10)
    clean_message = [message for message in recent_message if message.get('role')]
    return clean_message

def _extract_subject_and_rewritten_query(user_query, recent_message):
    llm = model_provider.llm_model()
    history_text = ''
    for message in reversed(recent_message):
        if message.get('role') == 'user':
            history_text += f'当前是用户提问，提问的问题是:{message.get('text')},这次识别的主体是:{message.get('subject_names')},问题重写后是:{message.get('rewrite_query')}\n'
        else:
            history_text += f'当前是助手回答，对于问题:{message.get('rewrite_query')}的回答是:{message.get('text')}'

    prompt = load_prompt('rewrite_and_subject_recognition')

    chain = prompt | llm | JsonOutputParser()

    result_dict = chain.invoke({"history_text": history_text, "query": user_query})

    return result_dict

def _query_milvus_subject(subject_names:list):
    """
    Query subject names from Milvus.
    Args:
        subject_names:主体名，例如['subject_name1',subject_name2]

    Returns:
        返回查询字典：{
            "subject_name1":[
                {"subject_name":"subject_name1.1","score":0.9},
                {"subject_name":"subject_name1.2","score":0.8}
            ],
            "subject_name2":[
                {"subject_name":"subject_name2.1","score":0.9},
                {"subject_name":"subject_name2.2","score":0.8}
            ]
        }
    """
    embedding_result = generate_embedding(subject_names)
    query_subject_dict = {}
    for i in range(len(subject_names)):
        dense_vector = embedding_result['dense'][i]
        sparse_vector = embedding_result['sparse'][i]

        reqs = create_hybrid_search_requests(dense_vector,sparse_vector,limit=10)
        res = hybrid_search(
            collection_name=settings.MILVUS_SUBJECT_NAME_COLLECTION,
            reqs=reqs,
            rerank_weight=(0.5,0.5),
            norm_score=True,
            limit=5
        )

        query_subject_dict[subject_names[i]] = [
            {
                "subject_name": subject.get('entity',{}).get("subject_name"),
                "score": subject.get('distance')
            }
            for subject in res[0]
        ]

    return query_subject_dict

def _confirmed_judge(milvus_subject_results):
    """
    根据Milvus查询结果，判断是否确认主体，以及是否需要提示用户选择主体
    Args:
        milvus_subject_results: Milvus查询结果
    Returns:
        {
            "confirmed_list": ["subject_name1", "subject_name2"],
            "optional_list": [["subject_name3", "subject_name4", "subject_name5"],["subject_name6", "subject_name7", "subject_name8"]]
        }
    """
    confirmed_list = []
    optional_list = []
    for subject_name,query_results in milvus_subject_results.items():
        confirmed_subject_list = [subject.get('subject_name') for subject in query_results if subject.get('score') >= 0.7]
        if confirmed_subject_list:
            confirmed_list.append(confirmed_subject_list[0])
            continue
        optional_subject_list = [subject.get('subject_name') for subject in query_results if 0.7> subject.get('score') >= 0.5]
        if optional_subject_list:
            optional_list.append(optional_subject_list[:3])
            continue
    return {
        'confirmed_list': confirmed_list,
        'optional_list': optional_list
    }

def _write_into_state(confidence_list,state,rewritten_query):
    confirmed_list = confidence_list.get('confirmed_list')
    optional_list = confidence_list.get('optional_list')

    if confirmed_list:
        state['subject_names'] = confirmed_list
        state['rewrite_query'] = rewritten_query
        return
    if optional_list:
        state['answer'] = f'当前识别的主体可能有多个，请您确定一下，再次发起请求。识别主体：{optional_list}'
        return

    state['answer'] = f'当前未识别到您的问题有设备名，请您重新输入。'
    return









