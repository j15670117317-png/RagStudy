from typing import TypedDict


class QueryState(TypedDict):
    user_query: str
    session_id: str

    subject_names: list[str]

    answer:str
