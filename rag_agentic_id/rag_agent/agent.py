import os, requests
from dataclasses import dataclass
from .config import MODEL_PROVIDER, MODEL_NAME
from .rag import RAGPipeline
from .tools import bmkg_latest_earthquake, weather_forecast

@dataclass
class LLMClient:
    provider: str = MODEL_PROVIDER
    model: str = MODEL_NAME

    def generate(self, prompt: str) -> str:
        p = self.provider.lower()
        if p == "openai":
            from openai import OpenAI
            client = OpenAI()
            resp = client.chat.completions.create(model=self.model, messages=[{"role":"user","content":prompt}])
            return resp.choices[0].message.content
        if p == "groq":
            from groq import Groq
            client = Groq(api_key=os.getenv("GROQ_API_KEY"))
            resp = client.chat.completions.create(model=self.model, messages=[{"role":"user","content":prompt}])
            return resp.choices[0].message.content
        if p == "gemini":
            import google.generativeai as genai
            genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
            model = genai.GenerativeModel(self.model)
            resp = model.generate_content(prompt)
            return resp.text
        if p == "ollama":
            r = requests.post("http://localhost:11434/api/generate", json={"model": self.model, "prompt": prompt, "stream": False}, timeout=120)
            r.raise_for_status()
            return r.json().get("response","")
        raise ValueError(f"Unknown provider: {self.provider}")

class Agent:
    def __init__(self):
        self.llm = LLMClient()
        self.rag = RAGPipeline()

    def _route(self, query: str) -> str:
        q = query.lower()
        if any(k in q for k in ["gempa", "earthquake", "guncangan"]):
            data = bmkg_latest_earthquake()
            return f"[BMKG] {data}"
        if any(k in q for k in ["cuaca", "weather", "suhu", "temperature"]):
            data = weather_forecast(-6.2, 106.8)  # Jakarta default
            return f"[Weather] {len(data['hours'])} jam data tersedia. Contoh: {data['hours'][:3]}"
        hits = self.rag.retrieve(query)
        prompt = self.rag.build_prompt(query, hits)
        return self.llm.generate(prompt)

    def ask(self, query: str) -> str:
        try:
            return self._route(query)
        except Exception as e:
            return f"Maaf, terjadi kesalahan: {e}"