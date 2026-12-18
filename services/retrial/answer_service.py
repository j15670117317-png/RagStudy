import logging

from model.model_provider import model_provider
from process.retrial.state import QueryState
from repositories.mongdb_store_repository import MongoDBStoreRepository
from schemas.ChatMessageSchema import ChatMessageSchema
from utils.load_prompt import load_prompt


def _judge_has_answer(state):
    answer = state.get('answer')

    if answer:
        logging.info('current state has answer,because subject is missing')
        return True

    return False


def _validate_data_(state):
    session_id = state.get('session_id')
    subject_names = state.get('subject_names')
    rewritten_query = state.get('rewrite_query')
    reranked_docs = state.get('reranked_docs')
    if not session_id or not subject_names or not rewritten_query or not reranked_docs:
        raise ValueError('missing data in generate answer')

    return session_id, subject_names, rewritten_query, reranked_docs


def _get_recent_chat_messages(session_id):
    mongo_store = MongoDBStoreRepository()
    message_list = mongo_store.get_recent_chat_message(session_id=session_id,limit=10)
    clean_message = [message for message in message_list if message.get('subject_names')]
    return clean_message

def _generate_answer_to_user(session_id,rewritten_query,reranked_docs,subject_names):
    llm = model_provider.llm_model()
    recent_message = _get_recent_chat_messages(session_id)
    history_text = "这是历史对话记录：\n"
    if recent_message:
        for message in reversed(recent_message):
            if message.get('role') == 'user':
                history_text += f"这次是用户的提问记录,原始问题为:{message.get('text')},问题重写后:{message.get('rewrite_query')},问题关联的item_name:{message.get('subject_names')}\n"
            if message.get('role') == 'assistant':
                history_text += f"本次是对用户问题回答记录,关于问题:{message.get('rewrite_query')}的回答! 回答内容为:{message.get('text')[:100]}....,关联的item_name:{message.get('subject_names')}\n"

    prompt = load_prompt('answer')

    chain = prompt | llm

    answer = chain.invoke({
        "history": history_text,
        "question": rewritten_query,
        "subject_names": subject_names,
        "context":reranked_docs
    })

    return answer.content
def answer_by_llm(state:QueryState)->QueryState:
    mongo_store = MongoDBStoreRepository()
    has_answer:bool = _judge_has_answer(state)
    if not has_answer:
        logging.info('current state has no answer')
        session_id, subject_names, rewritten_query, reranked_docs = _validate_data_(state)
        answer = _generate_answer_to_user(session_id,rewritten_query,reranked_docs,subject_names)
        state['answer'] = answer
    mongo_store.save_chat_message(message=ChatMessageSchema(
        session_id=state.get('session_id'),
        text=state.get('answer'),
        role='assistant',
        rewrite_query=state.get('rewrite_query'),
        subject_names=state.get('subject_names'),
    ))

    return state
