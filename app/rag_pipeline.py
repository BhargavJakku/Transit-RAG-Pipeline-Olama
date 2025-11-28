import os
from app.retriver import Retriver
from app.llama import LocalLlama

class RAGPipeline:
    def __init__(self):
        self.retriver = Retriver()
        self.llama = LocalLlama()
        print("RAGPipeline running in Ollama.")

    def build_prompt(self, query, retrieved_chunks):
        # join the retrieved chunks into a single context string
        context = "\n\n---\n\n".join(
            [f"Source: {chunk.get('source','unknown')}\nContent: {chunk.get('text','')}" for chunk in retrieved_chunks]
        )

        prompt = f"""You are TransitOPS AI, a grounded assistant for answering questions using official transit policy documents.

        You MUST follow these rules:
        1. ONLY use the context provided below.
        2. If the answer is not explicitly found in the context, respond with:
        "I cannot find this information in the provided documents."
        3. Do NOT guess. Do NOT hallucinate.
        4. Do NOT add outside knowledge or assumptions.
        5. Cite which chunk the answer came from when possible.

        ---------------------
        Context:
        {context}
        ---------------------

        User Question:
        {query}

        Based ONLY on the above context, provide a clear and accurate answer."""
        return prompt.strip()


    def answer_query(self, query, k=3):
        retrieved_chunks = self.retriver.embed_query(query, k=k)
        prompt = self.build_prompt(query, retrieved_chunks)
        answer = self.llama.generate(prompt)
        
        return {
            "query": query,
            "answer": answer,
            "retrieved_chunks": retrieved_chunks
        }

if __name__ == "__main__":
    pipeline = RAGPipeline()
    question = "Give me OTP delay timings?"
    results = pipeline.answer_query(question, k=3)

    print("\n=====================")
    print("QUESTION:", results["query"])
    print("=====================")
    print("ANSWER:", results["answer"])
    print("=====================")
    print("CHUNKS USED:")
    for i, c in enumerate(results.get("retrieved_chunks", [])):
        print(f"- {c.get('source', 'unknown')} (chunk {c.get('chunk_id', i)})")
    print("=====================")

