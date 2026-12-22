# AI Document Assistant (Hybrid RAG)

A simple, beginner-friendly Streamlit AI Document Assistant with:
- Local upload (`.pdf`, `.docx`, `.txt`, `.md`) and public Google Drive file/folder loading
- Separate extraction functions preserving file name and page number metadata
- Overlapping text chunking with chunk counts
- Local Sentence Transformers embeddings (`sentence-transformers/all-MiniLM-L6-v2`) cached and computed once per document change
- Hybrid search (metadata filtering + semantic similarity) with keyword reranking
- Grounded answers via Groq (`openai/gpt-oss-120b` / `openai/gpt-oss-20b`) with source citations

## Setup Locally

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
