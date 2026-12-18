from process.retrial.state import QueryState, create_test_state
from services.retrial.hyde_query_service import hyde_query


def node_hyde_query(state:QueryState)->QueryState:
    state = hyde_query(state)
    return {
        "hyde_query_result": state['hyde_query_result']
    }

if __name__ == "__main__":
    state = create_test_state(
        session_id="test_hyde_001",
        rewrite_query="HAK 180 烫金机怎么清洁外部设备?",
        subject_names=["HAK180烫金机"],
    )
    result = node_hyde_query(state)
    print(result)
