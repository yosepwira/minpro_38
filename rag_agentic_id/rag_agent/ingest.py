import re, requests
from typing import List, Dict
from .config import CHUNK_SIZE, CHUNK_OVERLAP
WIKI_API = "https://id.wikipedia.org/w/api.php"

def clean_text(t: str) -> str:
    t = re.sub(r"\s+", " ", t).strip()
    return t

def chunk(text: str, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP) -> List[str]:
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk_words = words[i:i+chunk_size]
        chunks.append(" ".join(chunk_words))
        i += (chunk_size - overlap) if (chunk_size - overlap) > 1 else chunk_size
    return chunks

def fetch_wikipedia_pages(titles: List[str]) -> Dict[str, str]:
    import time, requests
    s = requests.Session()
    s.headers.update({
        "User-Agent": "AgenticRAG/0.1 (contact: youremail@example.com)",
        "Accept": "application/json",
    })
    params = {
        "action": "query",
        "prop": "extracts",
        "explaintext": True,
        "titles": "|".join(titles),
        "format": "json",
        "formatversion": 2,
        "redirects": 1,
        "origin": "*",
    }
    for attempt in range(3):
        r = s.get(WIKI_API, params=params, timeout=30)
        if r.status_code in (403, 429, 500, 502, 503, 504):
            time.sleep(1.5 * (attempt + 1))
            continue
        r.raise_for_status()
        data = r.json()
        out = {page["title"]: page.get("extract", "")
               for page in data.get("query", {}).get("pages", [])}
        if not out or all(not v for v in out.values()):
            # fallback per judul
            per_title = {}
            for t in titles:
                pp = params.copy(); pp["titles"] = t
                rr = s.get(WIKI_API, params=pp, timeout=30)
                rr.raise_for_status()
                dd = rr.json()
                for pg in dd.get("query", {}).get("pages", []):
                    per_title[pg["title"]] = pg.get("extract", "")
            return per_title
        return out
    r.raise_for_status()


def prepare_documents(texts: Dict[str, str]):
    docs = []
    for title, content in texts.items():
        content = clean_text(content)
        for i, ch in enumerate(chunk(content)):
            docs.append({"text": ch, "source": "wikipedia", "title": title, "chunk_id": i})
    return docs