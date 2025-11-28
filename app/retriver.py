import os
import pickle
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

class Retriver:
    def __init__(self, index_path = "vector_store/faiss_index.idx", chunks_path="vector_store/chunks.pkl"):
        print("Loading FAISS index...")
        self.index = faiss.read_index(index_path)
        print("Loading chunks...")
        with open(chunks_path, "rb") as f:
            self.chunks = pickle.load(f)
        print("Retriver is ready.")

        print("Loading Embedding Model...")
        self.model = SentenceTransformer('all-MiniLM-L6-v2')

    def embed_query(self, query, k=3):
        print("Embedding Query...")
        query_vector = self.model.encode([query]).astype('float32')
        distances, indices = self.index.search(query_vector, k)

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            chunk = self.chunks[idx]
            results.append({
                "text": chunk["text"],
                "source": chunk["source"],
                "chunk_id": chunk["chunk_id"],
                "distance": float(dist)
            })

        return results
    

if __name__ == "__main__":
    retriver = Retriver()
    query = "What does the Operators log in onboard System?"
    results = retriver.embed_query(query, k=3)

    for r in results:
        print("\n--- RESULT ---")
        print("Source:", r["source"])
        print("Distance:", r["distance"])
        print("Text:", r["text"])
    