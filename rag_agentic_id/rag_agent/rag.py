from typing import List, Dict, Tuple
from .embeddings import Embeddings
from .vectordb import VectorDB
from .config import INDEX_DIR, EMBEDDING_MODEL, TOP_K

PROMPT = (
    "Jawab pertanyaan berikut menggunakan Bahasa Indonesia secara ringkas dan akurat.\n"
    "Jika relevan, sertakan kutipan sumber (judul + asal). Jika tidak tahu, akui dengan jujur.\n\n"
    "Pertanyaan: {question}\n\n"
    "Konteks:\n"
    "{context}\n\n"
    "Jawaban:"
)

class RAGPipeline:
    def __init__(self, index_dir=INDEX_DIR, embedding_model=EMBEDDING_MODEL, top_k=TOP_K):
        self.emb = Embeddings(embedding_model)
        self.db = VectorDB(index_dir).load()
        self.top_k = top_k

    def retrieve(self, question: str):
        qv = self.emb.embed_one(question)
        return self.db.search(qv, top_k=self.top_k)

    def format_context(self, hits) -> str:
        lines = []
        for score, meta in hits:
            lines.append(f"- ({score:.3f}) [{meta.get('title','?')}] {meta.get('text','')[:400]}")
        return "\n".join(lines)

    def build_prompt(self, question: str, hits) -> str:
        ctx = self.format_context(hits)
        return PROMPT.format(question=question, context=ctx)