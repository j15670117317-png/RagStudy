import copy
from typing import TypedDict


class QueryState(TypedDict):
    user_query: str
    session_id: str

    rewrite_query:str
    subject_names: list

    embedding_query_result: list
    hyde_query_result:list
    web_query_result:list
    title_recall_result:list

    rrf_fusion_result:list
    reranked_docs:list

    answer:str
graph_default_state:QueryState={
    "user_query": "",
    "session_id": "",
    "rewrite_query":"",
    "subject_names": [],
    "embedding_query_result": [],
    "hyde_query_result":[],
    "answer":"",
    "web_query_result":[],
    "rrf_fusion_result":[],
    "reranked_docs":[],
    "title_recall_result":[]
}
def create_test_state(**kwargs)->QueryState:
    """

    Args:
        **kwargs: 默认state需要更新的值，以kv键值对传入

    Returns:
        更新后的state
    """
    state = copy.deepcopy(graph_default_state)#由于state中有list，dict这些嵌套对象，所以需要深拷贝
    state.update(kwargs)

    return state

def init_retrial_state(**kwargs)->QueryState:
    """

    Args:
        **kwargs: 默认state需要更新的值，以kv键值对传入

    Returns:
        更新后的state
    """
    state = copy.deepcopy(graph_default_state)#由于state中有list，dict这些嵌套对象，所以需要深拷贝
    state.update(kwargs)

    return state
