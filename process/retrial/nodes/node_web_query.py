import asyncio

from process.retrial.state import QueryState, create_test_state
from services.retrial.web_query_service import web_query


def node_web_query(state:QueryState)->QueryState:
    state = asyncio.run(web_query(state))
    return {
        "web_query_result": state['web_query_result']
    }

if __name__ == "__main__":
    state = create_test_state(
        session_id="test_hyde_001",
        rewrite_query="HAK 180 烫金机怎么清洁外部设备?",
        subject_names=["HAK180烫金机"],
    )
    result =node_web_query(state)
    print(result)
