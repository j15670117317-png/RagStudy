from process.retrial.state import QueryState
from services.retrial.hyde_query_service import hyde_query


def node_hyde_query(state:QueryState)->QueryState:
    state = hyde_query(state)
    return {
        "hyde_query_result": state['hyde_query_result']
    }
