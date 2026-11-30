from collections import OrderedDict
from datetime import datetime
from langchain_core.documents import Document

import faiss
import numpy as np


def _normalize(vec: list[float]) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v

class EmbeddingLRU:
    def __init__(self, max_size: int,embed_fn):
        self.cache : OrderedDict[str,list[float]] = OrderedDict()
        self.max_size = max_size
        self.embed_fn = embed_fn
    def __call__(self,text:str):
        if text not in self.cache:
            self.cache[text] = self.embed_fn(text)
            if len(self.cache) > self.max_size:
                self.cache.popitem(last=False)
        else:
            self.cache.move_to_end(text)
        return self.cache[text]

class RetrievalCache:
    def __init__(self, max_size: int,dim:int, ttl:int = 3600,threshold:float = 0.95):
        self.cache : OrderedDict[int,dict] = OrderedDict()
        self.max_size = max_size
        self.threshold = threshold
        self.ttl = ttl
        self.dim = dim
        self.index = faiss.IndexFlatIP(self.dim)
    def get(self,embedding:list[float]):
        self._evict()
        if self.index.ntotal==0:
            return None
        similarities, indexes = self.index.search(_normalize(embedding).reshape(1,-1), 1)
        similarity,index = float(similarities[0][0]) , int(indexes[0][0])
        if index!=-1 and index in self.cache and similarity>=self.threshold:
            self.cache.move_to_end(index)
            self.cache[index]['timestamp'] = datetime.now()
            return self.cache[index]['doc']
        return None
    def put(self,embedding:list[float],doc:list[Document]):
        self._evict()
        embed = _normalize(embedding)
        self.cache[len(self.cache)] = {
            'emb':embed,
            'doc':doc,
            'timestamp':datetime.now()
        }
        self.index.add(embed.reshape(1,-1))
    def _evict(self):
        changed = False
        for i in [i for i,value in self.cache.items() if ((datetime.now() - value.get('timestamp')).total_seconds() > self.ttl )]:
            del self.cache[i]
            changed=True

        if self.cache and len(self.cache) > self.max_size:
            self.cache.popitem(last=False)
            changed=True
        if changed:
            self._rebuilder_index()
    def _rebuilder_index(self):
        values = self.cache.values()
        self.cache = OrderedDict((i,e)for i,e in enumerate(values))
        self.index = faiss.IndexFlatIP(self.dim)
        for i in self.cache:
            self.index.add(self.cache[i]['emb'].reshape(1,-1))
    def clear(self):
        self.cache.clear()
        self.index = faiss.IndexFlatIP(self.dim)

