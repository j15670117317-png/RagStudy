from typing import TypedDict


class QueryState(TypedDict):
    user_query: str
    session_id: str