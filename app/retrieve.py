"""Stage 5: hybrid retrieval (meaning + keywords + topic name)."""
import json
import re
import sys

from fastembed import TextEmbedding
from qdrant_client import QdrantClient
from rank_bm25 import BM25Okapi

MODEL = "BAAI/bge-small-en-v1.5"
COLLECTION = "handbook"
SECTION_WORDS = {
    "Practical checklist": ["checklist", "steps"],
    "Verification and evidence": ["verify", "validate", "evidence", "metric"],
    "Recommended approach": ["approach", "recommend", "failure"],
    "Example scenario": ["example", "scenario"],
}


def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def normalise(text):
    """Lowercase and drop plural 's', so 'objective' matches 'objectives'."""
    return " " + " ".join(w[:-1] if len(w) > 3 and w.endswith("s") else w
                          for w in words(text)) + " "


class Retriever:
    def __init__(self):
        with open("data/chunks.json", encoding="utf-8") as f:
            self.chunks = json.load(f)  # list position == chunk id
        self.client = QdrantClient(path="data/qdrant")
        self.model = TextEmbedding(MODEL)
        self.bm25 = BM25Okapi([words(c["embed_text"]) for c in self.chunks])

    def search(self, question, top_k=5):
        # 1. Search by meaning
        q = next(iter(self.model.query_embed(question))).tolist()
        hits = self.client.query_points(COLLECTION, query=q, limit=50).points
        by_meaning = [hit.id for hit in hits]

        # 2. Search by keywords
        scores = self.bm25.get_scores(words(question))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        by_keyword = [i for i in order[:50] if scores[i] > 0]

        # 3. Combine the two lists (reciprocal rank fusion)
        total = {}
        for ranking in (by_meaning, by_keyword):
            for rank, i in enumerate(ranking):
                total[i] = total.get(i, 0) + 1 / (60 + rank)

        # 4. Boost chunks whose topic is named in the question
        asked = normalise(question)
        wanted = [section for section, keys in SECTION_WORDS.items()
                  if any(k in question.lower() for k in keys)]
        for c in self.chunks:
            if normalise(c["topic"]) in asked:
                bonus = 1.5 if c["section"] in wanted else 1.0
                total[c["id"]] = total.get(c["id"], 0) + bonus

        best = sorted(total, key=total.get, reverse=True)[:top_k]
        return [{**self.chunks[i], "score": total[i]} for i in best]

    def close(self):
        self.client.close()


if __name__ == "__main__":
    retriever = Retriever()
    while True:
        question = input("\nAsk a question (or type exit): ").strip()
        if question.lower() == "exit":
            break
        if not question:
            continue
        for r in retriever.search(question):
            print(f"  {r['score']:.3f}  page {r['page']}  {r['topic']}  ({r['section']})")
    retriever.close()