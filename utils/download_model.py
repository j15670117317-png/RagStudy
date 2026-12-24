from modelscope.hub.snapshot_download import snapshot_download

snapshot_download("BAAI/bge-m3", local_dir="/Users/jingcenzan/models/bge-m3")
snapshot_download("BAAI/bge-reranker-large", local_dir="/Users/jingcenzan/models/bge-reranker-large")
print("下载完成")