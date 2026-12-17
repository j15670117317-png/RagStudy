from process.retrial.state import QueryState
from services.retrial.web_query_service import web_query


def node_web_query(state:QueryState)->QueryState:
    state = web_query(state)
    return {
        "web_query_result": state['web_query_result']
    }
