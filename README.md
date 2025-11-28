# AI Transit Policy Assistant (RAG System)
A Retrieval-Augmented Generation system for querying transit agency policy documents.

### Overview
This project implements a lightweight, modular Retrieval-Augmented Generation (RAG) system designed to provide accurate, document-grounded answers to questions about transit agency policies (e.g., ADA eligibility, On-Time Performance standards, rider conduct).
The system is optimized for clarity, maintainability, and enterprise security. It can operate with either cloud-hosted LLMs (OpenAI) or fully offline local models (via Ollama), making it suitable for both public portfolio use and secure internal deployments.

### Key Features
- Document Ingestion Pipeline : Converts transit policy documents into machine-processable text, supporting .txt (PDF support in progress).
- Chunking & Overlap Strategy : Recursive chunking designed to preserve semantic coherence and improve retrieval accuracy.
- Embedding Generation : Uses SentenceTransformers (MiniLM) for efficient vectorization of policy text (upgradeable to BGE embeddings).
- Semantic Vector Search (FAISS) : Stores embeddings in a FAISS index for low-latency similarity search.
- RAG Pipeline : Retrieves relevant document sections and constructs a grounded prompt for the LLM to ensure high-fidelity, non-hallucinatory responses.
- Flexible LLM Integration : OpenAI models (GPT-4o, GPT-4o-mini, etc.) **OR** Local inference via Ollama (Llama 3, Mistral, Gemma)
- Security-Focused Design: Vector store and chunk metadata remain local, No sensitive agency documents are committed to version control and LLM are local and data is not sent outside the org.

### To access this code: 
```
git clone <your-repo-url>
cd ai-transit-rag

python -m venv venv
Windows: venv\Scripts\activate

pip install -r requirements.txt

```
### Planned Enhancements
- PDF parsing and ingestion
- FastAPI REST endpoint for deployment
- Web-based chat interface
- Support for larger embedding models
- Evaluation suite for RAG retrieval accuracy
- Docker container for reproducible deployment
