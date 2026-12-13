from typing import TypedDict


class QueryState(TypedDict):
    user_query: str
    session_id: str

    rewrite_query:str
    subject_names: list

    embedding_query_result: list
    hyde_query_result:list

    answer:str
