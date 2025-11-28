"""This code section will ingest and process data using Recursive chunking strategy.
   Meaning: It  will break down large doc into smaller chuncks recursively for better handling untill desired size is achieved."""

# Import necessary libraries
import os
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss
import pickle

# Function to ingest and process data
def load_data(folder = "data"):
    docs = []

    for file in os.listdir(folder):
        if file.endswith(".txt"):
            with open(os.path.join(folder,file),"r",encoding="utf-8") as f:
                docs.append({"text":f.read(), "source":file})
    return docs

# Function to perform recursive chunking on documents
def recursive_chunking(docs, chunk_size=300, chunk_overlap=50):
    spiltter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " "]
    )

    chunked_docs = []
    for doc in docs:
        chunks = spiltter.split_text(doc["text"])
        for i, chunk in enumerate(chunks):
            chunked_docs.append({
                "text": chunk,
                "source": f"{doc['source']}",
                "chunk_id": i
            })
    return chunked_docs



# Function to embed documents using SentenceTransformer
def embed_chunks(chunks):
    print("Loading Embedding Model...")
    model = SentenceTransformer('all-MiniLM-L6-v2')

    print("Embedding Chunks...")
    texts =[chunk["text"] for chunk in chunks]
    vectors = model.encode(texts, show_progress_bar=True)

    vectors = np.array(vectors)
    return vectors


#Faiss index matching and saving.
def create_faiss_index(vector):
    dim = vector.shape[1]
    index = faiss.IndexFlatL2(dim)
    print("Creating FAISS Index...")
    index.add(vector)

    print("Index built with total vectors:", index.ntotal)
    
    return index


def save_faiss_index(index,chunks,path= "vector_store"):
    os.makedirs(path, exist_ok=True)

    faiss.write_index(index, os.path.join(path, "faiss_index.idx"))
    with open(os.path.join(path, "chunks.pkl"), "wb") as f:
        pickle.dump(chunks, f)
    print("FAISS index and chunks saved.")






if __name__ == "__main__":
    # Load data from the specified folder
    documents = load_data(folder="data")

    # Process documents using recursive chunking
    chunked_documents = recursive_chunking(documents)

    # Embed the chunked documents
    vectors = embed_chunks(chunked_documents)

    index = create_faiss_index(vectors)
    save_faiss_index(index, chunked_documents)


    # Print out the chunked documents for verification
    print(f"Loaded documents: {len(documents)}")
    print(f"Generated chunks: {len(chunked_documents)}")
    print("Example chunk:", chunked_documents[0])