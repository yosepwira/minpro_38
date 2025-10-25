import os, json
import faiss
import numpy as np
from typing import List, Dict, Any, Tuple

class VectorDB:
    def __init__(self, index_dir: str):
        self.index_dir = index_dir
        self.index_path = os.path.join(index_dir, "faiss.index")
        self.meta_path = os.path.join(index_dir, "metadatas.jsonl")
        self.index = None
        self.metadatas: List[Dict[str, Any]] = []

    def _load_meta(self):
        self.metadatas = []
        if os.path.exists(self.meta_path):
            with open(self.meta_path,"r",encoding="utf-8") as f:
                for line in f:
                    self.metadatas.append(json.loads(line))

    def _save_meta(self, metas: List[Dict[str, Any]], mode="a"):
        with open(self.meta_path, "a" if mode=="a" else "w", encoding="utf-8") as f:
            for m in metas:
                f.write(json.dumps(m, ensure_ascii=False)+"\n")

    def load(self):
        self._load_meta()
        if os.path.exists(self.index_path):
            self.index = faiss.read_index(self.index_path)
        return self

    def save(self):
        if self.index is not None:
            faiss.write_index(self.index, self.index_path)

    def rebuild(self, embeddings: np.ndarray, metadatas: List[Dict[str, Any]]):
        d = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(d)
        self.index.add(embeddings.astype("float32"))
        self.metadatas = metadatas
        with open(self.meta_path, "w", encoding="utf-8") as f:
            for m in metadatas:
                f.write(json.dumps(m, ensure_ascii=False)+"\n")
        self.save()

    def add(self, embeddings: np.ndarray, metadatas: List[Dict[str, Any]]):
        if self.index is None:
            self.rebuild(embeddings, metadatas)
            return
        self.index.add(embeddings.astype("float32"))
        self._save_meta(metadatas, mode="a")
        self.save()

    def search(self, query_emb: np.ndarray, top_k=4) -> List[Tuple[float, Dict[str, Any]]]:
        if self.index is None:
            raise RuntimeError("Index not loaded/built")
        D, I = self.index.search(query_emb.astype("float32").reshape(1,-1), top_k)
        results = []
        for score, idx in zip(D[0].tolist(), I[0].tolist()):
            if idx == -1: continue
            meta = self.metadatas[idx] if idx < len(self.metadatas) else {}
            results.append((float(score), meta))
        return results