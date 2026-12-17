from process.retrial.state import QueryState
from services.retrial.rerank_service import rerank_doc


def node_rerank(state:QueryState)->QueryState:
    state = rerank_doc(state)
    return state
