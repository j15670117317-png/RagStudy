import asyncio
import json
import logging

from agents.mcp import MCPServerStreamableHttp

from config.settings import settings
from process.retrial.state import QueryState, create_test_state


def _validate_data_rewritten(state:QueryState)->str:
    rewritten_query = state.get('rewrite_query')
    if not rewritten_query:
        logging.error('Rewritten query is missing')
        raise ValueError('Rewritten query is missing')

    return rewritten_query


async def _web_search_bailian_mcp(rewritten_query):
    async with MCPServerStreamableHttp(
            name="Streamable HTTP Python Server",
            params={
                "url": settings.AL_BAILIAN_BASE_URL,
                "headers": {"Authorization": f"Bearer {settings.AL_BAILIAN_API_KEY}"},
                "timeout": 10,
            },
            cache_tools_list=True,
    ) as server:

        tools = await server.list_tools()
        logging.debug('MCP Service connected, tools: %s', tools)
        result = await server.call_tool(
            tool_name = 'bailian_web_search',
            arguments={
                'query':rewritten_query,
                'count': 5
            }
        )
        logging.debug('MCP Service result: %s', result)
        return result


async def web_query(state:QueryState)->QueryState:
    rewritten_query = _validate_data_rewritten(state)
    try:
        web_result = await asyncio.wait_for(_web_search_bailian_mcp(rewritten_query), timeout=20)
    except Exception as e:
        logging.warning('web search failed or timed out, degrade to empty')
        state['web_query_result'] = []
        return state
    result_json = web_result.content[0].text
    result_dict = json.loads(result_json)
    #print(json.dumps(result_dict, ensure_ascii=False, indent=2))
    mcp_docs = result_dict.get('pages')
    state['web_query_result'] = [
        {
            'title': item.get('title'),
            'content': item.get('snippet'),
            'url': item.get('url')
        }
        for item in mcp_docs
    ]

    return state



if __name__ == '__main__':
    state = create_test_state(rewrite_query="123")
    web_query(state)
