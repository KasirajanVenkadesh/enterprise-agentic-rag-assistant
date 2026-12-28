"""Stage 4: store the vectors in Qdrant and search them."""
import json

import numpy as np
from fastembed import TextEmbedding
from qdrant_client import QdrantClient, models

MODEL = "BAAI/bge-small-en-v1.5"
COLLECTION = "handbook"

if __name__ == "__main__":
    with open("data/chunks.json", encoding="utf-8") as f:
        chunks = json.load(f)
    vectors = np.load("data/vectors.npy")

    client = QdrantClient(path="data/qdrant")

    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)
    client.create_collection(
        COLLECTION,
        vectors_config=models.VectorParams(size=vectors.shape[1],
                                           distance=models.Distance.COSINE),
    )

    points = [models.PointStruct(id=c["id"], vector=v.tolist(), payload=c)
              for c, v in zip(chunks, vectors)]
    client.upsert(COLLECTION, points=points)
    print("Stored:", client.count(COLLECTION).count)

    model = TextEmbedding(MODEL)
    question = "How should we get rid of data so it cannot be recovered?"
    q = next(iter(model.query_embed(question))).tolist()
    result = client.query_points(COLLECTION, query=q, limit=3)

    print("\nQuestion:", question)
    for hit in result.points:
        p = hit.payload
        print(f"  {hit.score:.3f}  page {p['page']}  {p['topic']}  ({p['section']})")

    client.close()