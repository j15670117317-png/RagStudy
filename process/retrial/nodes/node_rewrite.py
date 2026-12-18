from process.retrial.state import QueryState, create_test_state
from services.retrial.query_rewrite_service import query_rewrite


def node_rewrite(state:QueryState)->QueryState:
    state = query_rewrite(state)
    return state

if __name__ == '__main__':
    state = create_test_state(
        session_id="test_session_001",
        user_query="HAK 180 烫金机咋用啊？"
    )
    result = node_rewrite(state)
    print(result)