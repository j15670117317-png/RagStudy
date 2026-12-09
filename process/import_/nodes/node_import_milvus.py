from process.import_.state import ImportState, create_test_state
from services.import_.import_service import ingestion


def node_import_milvus(state:ImportState)->ImportState:
    state = ingestion(state)
    return state

if __name__ == '__main__':
    import json
    from config.settings import settings
    chunks_path = settings.PROJECT_ROOT / 'output' / 'hak180产品安全手册' / 'chunks_with_vector.json'
    test_state = create_test_state(
        file_title="hak180产品安全手册",  # 模拟文件标题
        file_name="hak180产品安全手册.pdf",  # 模拟原始文件名（兜底用）
        chunks_with_vector=json.loads(chunks_path.read_text(encoding='utf-8')),
    )
    try:
        result_state = node_import_milvus(test_state)
    except Exception as e:
        print(f"ingestion failed: {e}")
