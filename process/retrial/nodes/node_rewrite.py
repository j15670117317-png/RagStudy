from process.retrial.state import QueryState
from services.retrial.query_rewrite_service import query_rewrite


def node_rewrite(state:QueryState)->QueryState:
    state = query_rewrite(state)
    return state
