from process.retrial.state import QueryState
from services.retrial.embedding_query_service import embedding_query


def node_embedding_query(state:QueryState)->QueryState:
    state = embedding_query(state)
    return state
