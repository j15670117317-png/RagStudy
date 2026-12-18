"""批量入库脚本：遍历 data/ 下的 md/pdf，逐个走 import_graph_app。

用法（在 knowledge/ 目录下）：
    PYTHONPATH=. python cli/import_cli.py                     # data/ 下全部 md+pdf
    PYTHONPATH=. python cli/import_cli.py --type md           # 只入 markdown
    PYTHONPATH=. python cli/import_cli.py --dir data/UserGuide --type pdf
    PYTHONPATH=. python cli/import_cli.py --limit 5           # 先试跑 5 个
    PYTHONPATH=. python cli/import_cli.py --dry-run           # 只列出文件不入库
    PYTHONPATH=. python cli/import_cli.py --force             # 忽略已入库记录，全部重跑

默认自动跳过 Milvus 中已存在的 file_title（断点续跑）；中途暂停后直接重跑同一命令即可继续。
"""
import argparse
import json
import logging
import time
from pathlib import Path

from config.settings import settings
from process.import_.main_graph import import_graph_app
from process.import_.state import create_test_state
from utils.milvus_utils import get_milvus_client

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')


def collect_files(data_dir: Path, file_type: str) -> list[Path]:
    exts = {'md': ['.md'], 'pdf': ['.pdf'], 'all': ['.md', '.pdf']}[file_type]
    files = [p for p in sorted(data_dir.rglob('*')) if p.suffix.lower() in exts]
    return files


def main():
    parser = argparse.ArgumentParser(description='批量入库 data 下的文档')
    parser.add_argument('--dir', default=str(settings.PROJECT_ROOT / 'data'), help='扫描目录')
    parser.add_argument('--type', choices=['md', 'pdf', 'all'], default='all', help='文件类型')
    parser.add_argument('--limit', type=int, default=0, help='最多入库几个文件，0=不限')
    parser.add_argument('--dry-run', action='store_true', help='只列出文件，不执行入库')
    parser.add_argument('--force', action='store_true', help='不跳过已入库文件，全部重新入库')
    args = parser.parse_args()

    data_dir = Path(args.dir)
    if not data_dir.is_dir():
        raise SystemExit(f'目录不存在: {data_dir}')

    files = collect_files(data_dir, args.type)

    if not args.force:
        client = get_milvus_client()
        if client.has_collection(settings.MILVUS_CHUNK_COLLECTION):
            rows = client.query(settings.MILVUS_CHUNK_COLLECTION, filter='',
                                output_fields=['file_title'], limit=16384)
            imported = {r['file_title'] for r in rows}
            before = len(files)
            files = [f for f in files if f.stem not in imported]
            logging.info(f'跳过已入库 {before - len(files)} 个，剩余 {len(files)} 个（--force 可强制全量重跑）')

    if args.limit > 0:
        files = files[:args.limit]

    logging.info(f'共找到 {len(files)} 个文件 (dir={data_dir}, type={args.type})')
    if args.dry_run:
        for f in files:
            print(f)
        return

    succeeded, failed = [], []
    start = time.time()
    for i, file_path in enumerate(files, 1):
        logging.info(f'[{i}/{len(files)}] 开始入库: {file_path.name}')
        try:
            state = create_test_state(import_file_path=str(file_path))
            import_graph_app.invoke(state)
            succeeded.append(str(file_path))
            logging.info(f'[{i}/{len(files)}] 成功: {file_path.name}')
        except Exception as e:
            failed.append({'file': str(file_path), 'error': str(e)})
            logging.error(f'[{i}/{len(files)}] 失败: {file_path.name} -> {e}')

    elapsed = time.time() - start
    logging.info(f'完成: 成功 {len(succeeded)} / 失败 {len(failed)} / 总计 {len(files)}，耗时 {elapsed:.0f}s')

    if failed:
        report_path = settings.PROJECT_ROOT / 'output' / f'import_failed_{time.strftime("%Y%m%d_%H%M%S")}.json'
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(failed, ensure_ascii=False, indent=2), encoding='utf-8')
        logging.info(f'失败清单已写入: {report_path}')


if __name__ == '__main__':
    main()
