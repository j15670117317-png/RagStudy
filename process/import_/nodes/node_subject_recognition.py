from process.import_.state import ImportState, create_test_state
from services.import_.subject_recognition_service import subject_recognition

def node_subject_recognition(state:ImportState) -> ImportState:
    state = subject_recognition(state)
    return state

if __name__ == '__main__':
    from config.settings import settings
    import json
    import logging
    logging.basicConfig(level=logging.INFO)
    md_dir = settings.PROJECT_ROOT / 'output' / 'hak180产品安全手册'
    md_path = md_dir / 'hak180产品安全手册.md'
    chunks_path = md_dir  / 'chunks.json'

    test_state = create_test_state(
        file_title= "hak180产品安全手册",  # 模拟文件标题
        file_name="hak180产品安全手册.pdf",  # 模拟原始文件名（兜底用）
        chunks= json.loads(chunks_path.read_text(encoding='utf-8')),
        md_path=md_path
    )
    result = node_subject_recognition(test_state)

    logging.info("=== 商品名称识别节点本地测试完成 ===")
    logging.info(f"识别主体名称：{result.get('subject_name')}")
    logging.info(f"切片数量：{len(result.get('chunks', []))}")
    logging.info(f"第一个切片主体名称：{result.get('chunks', [{}])[0].get('subject_name')}")
