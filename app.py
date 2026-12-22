import io
import os
import re
import tempfile
from typing import Dict, List, Optional, Tuple

import gdown
import numpy as np
import requests
import streamlit as st
from docx import Document
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------
# Page Config & Constants
# ---------------------------------------------------------
st.set_page_config(
    page_title="AI Document Assistant (Hybrid RAG)",
    page_icon="📄",
    layout="wide",
)

SUPPORTED_EXTENSIONS = (".pdf", ".docx", ".txt", ".md")
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"
GROQ_MODEL_OPTIONS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
]


# ---------------------------------------------------------
# Cached Resources (loaded once per app server)
# ---------------------------------------------------------
@st.cache_resource(show_spinner="Loading embedding model...")
def load_embedding_model() -> SentenceTransformer:
    """Load the open-source Sentence Transformers model once."""
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


def get_groq_client() -> Optional[Groq]:
    """Read GROQ_API_KEY from Streamlit Secrets (or env fallback). Never hardcoded."""
    api_key = None
    try:
        api_key = st.secrets.get("GROQ_API_KEY")
    except Exception:
        api_key = None

    if not api_key:
        api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        return None
    return Groq(api_key=api_key)


# ---------------------------------------------------------
# 1. Separate Extraction Functions (preserving file_name & page)
# ---------------------------------------------------------
def extract_pdf(file_bytes: bytes, file_name: str) -> List[Dict]:
    """Extract text page-by-page from a PDF file."""
    pages = []
    reader = PdfReader(io.BytesIO(file_bytes))
    for page_idx, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            pages.append({
                "file_name": file_name,
                "page": page_idx,
                "text": text,
            })
    return pages


def extract_docx(file_bytes: bytes, file_name: str) -> List[Dict]:
    """Extract text from paragraphs and tables in a DOCX file."""
    doc = Document(io.BytesIO(file_bytes))
    parts = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
            if row_text:
                parts.append(row_text)
    full_text = "\n".join(parts).strip()
    if not full_text:
        return []
    return [{"file_name": file_name, "page": None, "text": full_text}]


def extract_txt(file_bytes: bytes, file_name: str) -> List[Dict]:
    """Extract text from a plain TXT file."""
    text = file_bytes.decode("utf-8", errors="replace").strip()
    if not text:
        return []
    return [{"file_name": file_name, "page": None, "text": text}]


def extract_md(file_bytes: bytes, file_name: str) -> List[Dict]:
    """Extract text from a Markdown (MD) file."""
    text = file_bytes.decode("utf-8", errors="replace").strip()
    if not text:
        return []
    return [{"file_name": file_name, "page": None, "text": text}]


def extract_document(file_bytes: bytes, file_name: str) -> List[Dict]:
    """Route a file to the right extraction function based on extension."""
    ext = os.path.splitext(file_name)[1].lower()
    if ext == ".pdf":
        return extract_pdf(file_bytes, file_name)
    if ext == ".docx":
        return extract_docx(file_bytes, file_name)
    if ext == ".txt":
        return extract_txt(file_bytes, file_name)
    if ext == ".md":
        return extract_md(file_bytes, file_name)
    return []


# ---------------------------------------------------------
# 2. Chunking (with overlap + metadata)
# ---------------------------------------------------------
def chunk_documents(
    pages: List[Dict],
    chunk_size: int = 500,
    chunk_overlap: int = 100,
) -> List[Dict]:
    """Split extracted pages into overlapping character chunks with metadata."""
    chunks = []
    step = max(chunk_size - chunk_overlap, 1)

    for entry in pages:
        text = entry["text"]
        file_name = entry["file_name"]
        page = entry["page"]

        start = 0
        chunk_idx = 0
        while start < len(text):
            end = start + chunk_size
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append({
                    "chunk_id": f"{file_name}::p{page or 'na'}::c{chunk_idx}",
                    "file_name": file_name,
                    "page": page,
                    "text": chunk_text,
                })
                chunk_idx += 1
            if end >= len(text):
                break
            start += step

    return chunks


# ---------------------------------------------------------
# 3. Embeddings & Storage (normalized for fast cosine similarity)
# ---------------------------------------------------------
def embed_chunks(chunks: List[Dict], model: SentenceTransformer) -> np.ndarray:
    """Create normalized vector embeddings for all chunks."""
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return np.asarray(embeddings, dtype=np.float32)


# ---------------------------------------------------------
# 4. Hybrid Search (metadata filter + semantic + keyword) & Reranking
# ---------------------------------------------------------
def keyword_overlap_score(query: str, text: str) -> float:
    """Simple lexical overlap score between query terms and chunk text."""
    stopwords = {"the", "a", "an", "is", "are", "of", "in", "to", "for", "and", "or", "on", "with", "as", "by", "what", "how"}
    q_tokens = {w for w in re.findall(r"[a-zA-Z0-9]+", query.lower()) if w not in stopwords and len(w) > 1}
    if not q_tokens:
        return 0.0
    t_tokens = set(re.findall(r"[a-zA-Z0-9]+", text.lower()))
    return len(q_tokens & t_tokens) / len(q_tokens)


def hybrid_search_and_rerank(
    query: str,
    chunks: List[Dict],
    embeddings: np.ndarray,
    model: SentenceTransformer,
    selected_file: str = "All Files",
    top_k_candidates: int = 8,
    top_n_final: int = 4,
) -> List[Dict]:
    """
    1) Apply metadata filter (file_name)
    2) Score candidates with semantic similarity (cosine)
    3) Rerank top candidates by blending semantic + exact keyword match
    """
    if not chunks or embeddings is None or len(chunks) == 0:
        return []

    # Metadata filter
    valid_indices = [
        i for i, c in enumerate(chunks)
        if selected_file == "All Files" or c["file_name"] == selected_file
    ]
    if not valid_indices:
        return []

    # Semantic similarity (dot product of L2-normalized vectors = cosine similarity)
    query_vec = model.encode([query], normalize_embeddings=True)[0].astype(np.float32)
    filtered_embs = embeddings[valid_indices]
    semantic_scores = filtered_embs @ query_vec

    # Select top candidates broadly
    candidate_order = np.argsort(semantic_scores)[::-1][:top_k_candidates]

    # Rerank carefully using semantic (70%) + keyword overlap (30%)
    reranked = []
    for pos in candidate_order:
        global_idx = valid_indices[int(pos)]
        chunk = chunks[global_idx]
        sem_score = float(semantic_scores[int(pos)])
        kw_score = keyword_overlap_score(query, chunk["text"])
        combined_score = (0.7 * sem_score) + (0.3 * kw_score)
        reranked.append({
            **chunk,
            "semantic_score": round(sem_score, 4),
            "keyword_score": round(kw_score, 4),
            "score": round(combined_score, 4),
        })

    reranked.sort(key=lambda x: x["score"], reverse=True)
    return reranked[:top_n_final]


# ---------------------------------------------------------
# 5. Google Drive Loader (Public file or folder links)
# ---------------------------------------------------------
def _extract_drive_file_id(url: str) -> Optional[str]:
    patterns = [
        r"/file/d/([a-zA-Z0-9_-]+)",
        r"[?&]id=([a-zA-Z0-9_-]+)",
        r"/document/d/([a-zA-Z0-9_-]+)",
    ]
    for pat in patterns:
        match = re.search(pat, url)
        if match:
            return match.group(1)
    return None


def load_from_google_drive(drive_url: str) -> Tuple[List[Tuple[str, bytes]], List[str]]:
    """Download supported PDF, TXT, or MD files from a public Google Drive link."""
    loaded_files: List[Tuple[str, bytes]] = []
    errors: List[str] = []
    drive_url = drive_url.strip()

    if not drive_url:
        return loaded_files, ["Please paste a Google Drive file or folder link."]

    try:
        # Case A: Folder link
        if "/folders/" in drive_url:
            with tempfile.TemporaryDirectory() as tmpdir:
                downloaded = gdown.download_folder(
                    url=drive_url,
                    output=tmpdir,
                    quiet=True,
                    use_cookies=False,
                )
                if not downloaded:
                    return loaded_files, ["No files downloaded. Make sure the Drive folder is set to 'Anyone with the link'."]

                for path in downloaded:
                    fname = os.path.basename(path)
                    if fname.lower().endswith(SUPPORTED_EXTENSIONS) and os.path.isfile(path):
                        with open(path, "rb") as f:
                            loaded_files.append((fname, f.read()))
            return loaded_files, errors

        # Case B: Single file link
        file_id = _extract_drive_file_id(drive_url)
        if not file_id:
            return loaded_files, ["Could not find a valid Google Drive file or folder ID in the link."]

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = gdown.download(
                id=file_id,
                output=os.path.join(tmpdir, ""),
                quiet=True,
                fuzzy=True,
            )
            if out_path and os.path.isfile(out_path):
                fname = os.path.basename(out_path)
                if not fname.lower().endswith(SUPPORTED_EXTENSIONS):
                    # Check if Google Drive returned a filename via fallback HTTP header
                    fname = f"drive_{file_id}.pdf"
                with open(out_path, "rb") as f:
                    loaded_files.append((fname, f.read()))
            else:
                # Fallback direct download attempt
                direct_url = f"https://drive.google.com/uc?export=download&id={file_id}"
                resp = requests.get(direct_url, timeout=30)
                if resp.status_code == 200 and resp.content:
                    fname = f"drive_{file_id}.txt"
                    cd = resp.headers.get("Content-Disposition", "")
                    m = re.search(r'filename="?([^";]+)"?', cd)
                    if m:
                        fname = m.group(1)
                    loaded_files.append((fname, resp.content))
                else:
                    errors.append("Failed to download file. Ensure sharing is set to 'Anyone with the link'.")

    except Exception as e:
        errors.append(f"Google Drive error: {e}")

    return loaded_files, errors


# ---------------------------------------------------------
# LLM Generation (Groq)
# ---------------------------------------------------------
def generate_answer(
    client: Groq,
    model_name: str,
    query: str,
    retrieved_chunks: List[Dict],
) -> str:
    """Build a grounded prompt from retrieved chunks and call Groq."""
    context_blocks = []
    for i, c in enumerate(retrieved_chunks, start=1):
        page_label = f"Page {c['page']}" if c["page"] is not None else "Page N/A"
        context_blocks.append(
            f"[Source {i}] File: {c['file_name']} | {page_label}\n{c['text']}"
        )
    context_text = "\n\n---\n\n".join(context_blocks)

    system_prompt = (
        "You are a helpful AI Document Assistant. Answer the user's question using ONLY "
        "the provided document context. If the answer is not in the context, say clearly "
        "that you could not find it in the uploaded documents. Keep answers concise and cite "
        "the source file name and page number where available."
    )
    user_prompt = f"Context:\n{context_text}\n\nQuestion: {query}"

    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
    )
    return response.choices[0].message.content


# ---------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------
def init_state():
    defaults = {
        "raw_files": {},        # {file_name: bytes}
        "pages": [],            # List of extracted page dicts
        "chunks": [],           # List of chunk dicts
        "embeddings": None,     # np.ndarray of shape (num_chunks, dim)
        "chat_history": [],     # List of {question, answer, sources}
        "index_signature": "",  # Avoid reprocessing/re-embedding unchanged docs
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def process_and_index_all(chunk_size: int, chunk_overlap: int):
    """Extract, chunk, and embed all loaded files ONLY when needed."""
    raw_files = st.session_state.raw_files
    if not raw_files:
        return

    signature = f"{sorted((k, len(v)) for k, v in raw_files.items())}|{chunk_size}|{chunk_overlap}"
    if signature == st.session_state.index_signature and st.session_state.embeddings is not None:
        return  # Already processed & embedded

    with st.spinner("Extracting, chunking, and embedding documents (runs once)..."):
        all_pages = []
        for fname, fbytes in raw_files.items():
            all_pages.extend(extract_document(fbytes, fname))

        chunks = chunk_documents(all_pages, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        model = load_embedding_model()
        embeddings = embed_chunks(chunks, model) if chunks else None

        st.session_state.pages = all_pages
        st.session_state.chunks = chunks
        st.session_state.embeddings = embeddings
        st.session_state.index_signature = signature


# ---------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------
init_state()

st.title("📄 AI Document Assistant")
st.caption("Beginner-friendly Hybrid RAG (Metadata Filter + Semantic Search + Reranking) powered by Sentence Transformers & Groq.")

with st.sidebar:
    st.header("1. Document Sources")

    # Local Upload
    uploaded_files = st.file_uploader(
        "Upload PDF, DOCX, TXT, or MD files",
        type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True,
    )
    if uploaded_files:
        for uf in uploaded_files:
            st.session_state.raw_files[uf.name] = uf.getvalue()

    # Google Drive Link
    st.subheader("Or Load from Google Drive")
    drive_link = st.text_input(
        "Paste public Drive file or folder link",
        placeholder="https://drive.google.com/drive/folders/...",
    )
    if st.button("Load from Google Drive"):
        g_files, g_errors = load_from_google_drive(drive_link)
        for err in g_errors:
            st.error(err)
        if g_files:
            for fname, fbytes in g_files:
                st.session_state.raw_files[fname] = fbytes
            st.success(f"Loaded {len(g_files)} file(s) from Google Drive.")

    st.divider()
    st.header("2. Pipeline Settings")
    selected_model = st.selectbox("Groq Model", GROQ_MODEL_OPTIONS, index=0)
    chunk_size = st.slider("Chunk Size (chars)", 250, 1200, 500, 50)
    chunk_overlap = st.slider("Chunk Overlap (chars)", 0, 300, 100, 25)
    top_n = st.slider("Top Sources to Retrieve", 1, 8, 4)

    if st.button("Clear All Documents"):
        st.session_state.raw_files = {}
        st.session_state.pages = []
        st.session_state.chunks = []
        st.session_state.embeddings = None
        st.session_state.chat_history = []
        st.session_state.index_signature = ""
        st.rerun()

# Run extraction/chunking/embedding once whenever files or chunk settings change
if st.session_state.raw_files:
    process_and_index_all(chunk_size, chunk_overlap)

# Show extracted document summary & chunk count
if st.session_state.raw_files:
    col1, col2, col3 = st.columns(3)
    col1.metric("Loaded Files", len(st.session_state.raw_files))
    col2.metric("Extracted Sections/Pages", len(st.session_state.pages))
    col3.metric("Created Chunks", len(st.session_state.chunks))

    with st.expander("View Extracted Document Info", expanded=False):
        for fname in sorted(st.session_state.raw_files.keys()):
            file_pages = [p for p in st.session_state.pages if p["file_name"] == fname]
            file_chunks = [c for c in st.session_state.chunks if c["file_name"] == fname]
            st.write(f"**{fname}** — {len(file_pages)} page(s)/section(s), {len(file_chunks)} chunk(s)")

    # Metadata filter for hybrid search
    file_filter_options = ["All Files"] + sorted(st.session_state.raw_files.keys())
    selected_file_filter = st.selectbox("Filter search by document (metadata filter)", file_filter_options)
else:
    st.info("Upload local files or paste a public Google Drive link in the sidebar to get started.")
    selected_file_filter = "All Files"

st.divider()

# Chat Input
groq_client = get_groq_client()
if not groq_client:
    st.warning("GROQ_API_KEY not found. Add it in Streamlit Secrets (`.streamlit/secrets.toml`) to enable AI answers.")

query = st.chat_input("Ask a question about your documents...")
if query:
    if not st.session_state.chunks:
        st.warning("Please upload or load at least one document first.")
    elif not groq_client:
        st.error("Missing GROQ_API_KEY in Streamlit Secrets.")
    else:
        with st.spinner("Searching, reranking, and generating answer..."):
            model = load_embedding_model()
            sources = hybrid_search_and_rerank(
                query=query,
                chunks=st.session_state.chunks,
                embeddings=st.session_state.embeddings,
                model=model,
                selected_file=selected_file_filter,
                top_k_candidates=max(top_n * 2, 8),
                top_n_final=top_n,
            )
            answer = generate_answer(groq_client, selected_model, query, sources)
            st.session_state.chat_history.append({
                "question": query,
                "answer": answer,
                "sources": sources,
            })

# Display Chat History with Sources
for item in st.session_state.chat_history:
    with st.chat_message("user"):
        st.write(item["question"])
    with st.chat_message("assistant"):
        st.write(item["answer"])
        with st.expander("Sources Used"):
            for idx, src in enumerate(item["sources"], start=1):
                page_str = f"Page {src['page']}" if src["page"] is not None else "Page N/A"
                st.markdown(
                    f"**Source {idx}:** `{src['file_name']}` | **{page_str}** | "
                    f"Score: `{src['score']}` (semantic: `{src['semantic_score']}`, keyword: `{src['keyword_score']}`)"
                )
                st.caption(src["text"])
                st.divider()
