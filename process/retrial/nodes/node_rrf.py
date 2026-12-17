from process.retrial.state import QueryState
from services.retrial.rrf_service import fuse_by_rrf


def node_rrf(state:QueryState)->QueryState:
    state = fuse_by_rrf(state)
    return state