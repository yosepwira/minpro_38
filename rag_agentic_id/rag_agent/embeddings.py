from sentence_transformers import SentenceTransformer
from typing import List
import numpy as np

class Embeddings:
    def __init__(self, model_name: str):
        self.model = SentenceTransformer(model_name)
    def embed(self, texts: List[str]) -> np.ndarray:
        return np.array(self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False))
    def embed_one(self, text: str) -> np.ndarray:
        return self.embed([text])[0]