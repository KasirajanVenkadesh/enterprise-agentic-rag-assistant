import json

import numpy as np
from fastembed import TextEmbedding

MODEL = "BAAI/bge-small-en-v1.5"

if __name__ == "__main__":
    with open("data/chunks.json", encoding="utf-8") as f:
        chunks = json.load(f)

    model = TextEmbedding(MODEL)  # downloads the model on the first run
    texts = [c["embed_text"] for c in chunks]
    vectors = np.array(list(model.passage_embed(texts)))
    np.save("data/vectors.npy", vectors)
    print("Vectors:", vectors.shape)

    question = "How should we get rid of data so it cannot be recovered?"
    q = np.array(next(iter(model.query_embed(question))))
    scores = vectors @ q / (np.linalg.norm(vectors, axis=1) * np.linalg.norm(q))
    print("\nQuestion:", question)
    for i in np.argsort(scores)[::-1][:3]:
        c = chunks[i]
        print(f"  {scores[i]:.3f}  page {c['page']}  {c['topic']}  ({c['section']})")