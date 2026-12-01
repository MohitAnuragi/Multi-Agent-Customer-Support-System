"""Lightweight retrieval over the store policy document (TF-IDF + cosine similarity).

Keeps the project free to run (no embedding API). The interface (`search(query, k)`)
lets you swap in a vector store later without touching the agent.
"""

from functools import lru_cache
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

POLICY_PATH = Path(__file__).with_name("policies.md")


def _load_sections(path: Path) -> list[dict[str, str]]:
    sections, title, lines = [], None, []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("# "):
            if title:
                sections.append({"title": title, "text": " ".join(lines).strip()})
            title, lines = line[2:].strip(), []
        elif line.strip():
            lines.append(line.strip())
    if title:
        sections.append({"title": title, "text": " ".join(lines).strip()})
    return sections


class PolicyRetriever:
    def __init__(self, path: Path = POLICY_PATH):
        self.sections = _load_sections(path)
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        corpus = [f"{s['title']} {s['title']} {s['text']}" for s in self.sections]
        self.matrix = self.vectorizer.fit_transform(corpus)

    def search(self, query: str, k: int = 2, min_score: float = 0.05) -> list[dict]:
        scores = cosine_similarity(self.vectorizer.transform([query]), self.matrix)[0]
        ranked = sorted(zip(scores, self.sections, strict=True), key=lambda x: x[0], reverse=True)[:k]
        return [{**s, "score": round(float(sc), 3)} for sc, s in ranked if sc >= min_score]


@lru_cache
def get_retriever() -> PolicyRetriever:
    return PolicyRetriever()
