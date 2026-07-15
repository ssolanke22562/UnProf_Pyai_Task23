import os
import sys
import argparse
import time
import logging
from typing import List, Dict, Any, Optional
import numpy as np
import faiss
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
import pypdf
from google import genai
from google.genai import errors

# LangChain Imports for Chat Message History and Memory
try:
    from langchain_core.chat_history import InMemoryChatMessageHistory
    from langchain_core.messages import HumanMessage, AIMessage
except ImportError:
    InMemoryChatMessageHistory = None
    HumanMessage = None
    AIMessage = None


# Configure Logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("rag-app")

# Initialize global list for in-memory log display in UI
system_logs: List[Dict[str, Any]] = []

def add_log(message: str, level: str = "INFO"):
    log_entry = {
        "timestamp": time.strftime("%H:%M:%S"),
        "message": message,
        "level": level
    }
    system_logs.append(log_entry)
    logger.info(message)
    # Keep only the last 100 logs
    if len(system_logs) > 100:
        system_logs.pop(0)

# Initialize FastAPI App
app = FastAPI(title="RAG Playground API")

# Enable CORS for local development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for RAG pipeline components
embedding_model: Optional[SentenceTransformer] = None
faiss_index: Optional[faiss.Index] = None
# Map vector ID -> chunk metadata (text, source, etc.)
chunk_metadata_store: Dict[int, Dict[str, Any]] = {}
vector_id_counter = 0

# Configurable settings
EMBEDDING_DIM = 384  # Dimension of 'all-MiniLM-L6-v2' model
INDEX_TYPE = "FlatL2"  # Options: FlatL2, IVFFlat, HNSW

# Database Persistence Settings
import json
DB_DIR = os.path.dirname(os.path.abspath(__file__))
FAISS_INDEX_PATH = os.path.join(DB_DIR, "faiss_index.bin")
METADATA_PATH = os.path.join(DB_DIR, "vector_metadata.json")
DEFAULT_PDF = os.path.join(DB_DIR, "earthquake_report.pdf")

def save_vector_db():
    global faiss_index, chunk_metadata_store, vector_id_counter, INDEX_TYPE
    if faiss_index is None:
        return
    try:
        add_log("Saving FAISS index and metadata to disk...")
        faiss.write_index(faiss_index, FAISS_INDEX_PATH)
        metadata = {
            "index_type": INDEX_TYPE,
            "vector_id_counter": vector_id_counter,
            "store": {str(k): v for k, v in chunk_metadata_store.items()}
        }
        with open(METADATA_PATH, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=4)
        add_log("Vector Database successfully saved to disk.")
    except Exception as e:
        add_log(f"Failed to save vector database to disk: {str(e)}", "ERROR")

def load_vector_db() -> bool:
    global faiss_index, chunk_metadata_store, vector_id_counter, INDEX_TYPE
    try:
        if os.path.exists(FAISS_INDEX_PATH) and os.path.exists(METADATA_PATH):
            add_log("Loading existing FAISS index and metadata from disk...")
            faiss_index = faiss.read_index(FAISS_INDEX_PATH)
            with open(METADATA_PATH, "r", encoding="utf-8") as f:
                metadata = json.load(f)
            INDEX_TYPE = metadata.get("index_type", "FlatL2")
            vector_id_counter = metadata.get("vector_id_counter", 0)
            chunk_metadata_store = {int(k): v for k, v in metadata.get("store", {}).items()}
            add_log(f"Vector Database loaded successfully! Total chunks: {faiss_index.ntotal}")
            return True
        else:
            add_log("No existing Vector Database found on disk.")
            return False
    except Exception as e:
        add_log(f"Failed to load vector database from disk: {str(e)}", "ERROR")
        return False

def auto_ingest_default_pdf():
    global faiss_index
    if faiss_index is None or faiss_index.ntotal > 0:
        return
    if os.path.exists(DEFAULT_PDF):
        add_log(f"Auto-ingesting default PDF: {os.path.basename(DEFAULT_PDF)}...")
        try:
            raw_text = parse_pdf(DEFAULT_PDF)
            _process_and_add_chunk(raw_text, os.path.basename(DEFAULT_PDF), chunk_size=500, chunk_overlap=50)
            add_log("Default PDF auto-ingestion completed!")
        except Exception as e:
            add_log(f"Failed to auto-ingest default PDF: {str(e)}", "ERROR")


def load_embedding_model():
    global embedding_model
    try:
        add_log("Loading local embedding model 'all-MiniLM-L6-v2' (approx. 90MB)...")
        # Load local model. Downloads on first use and caches locally.
        embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
        add_log("Embedding model loaded successfully! Vector Dimension: 384")
    except Exception as e:
        add_log(f"Failed to load embedding model: {str(e)}", "ERROR")
        raise e

def init_faiss_index(index_type: str = "FlatL2"):
    global faiss_index, INDEX_TYPE
    INDEX_TYPE = index_type
    try:
        if index_type == "FlatL2":
            faiss_index = faiss.IndexFlatL2(EMBEDDING_DIM)
            add_log("Initialized FAISS IndexFlatL2 (Brute-force Exact L2 search).")
        elif index_type == "HNSW":
            # M = 16 (number of connections per node), EfSearch = 32, EfConstruction = 64
            faiss_index = faiss.IndexHNSWFlat(EMBEDDING_DIM, 16)
            # FAISS HNSW flat default params
            add_log("Initialized FAISS IndexHNSW (Hierarchical Navigable Small World Graph search).")
        elif index_type == "IVFFlat":
            # IVFFlat requires clustering training. For simplicity and dynamic scaling in memory,
            # we use IndexIVFFlat but train it with FlatL2 quantizer.
            # Using FlatL2 quantizer
            quantizer = faiss.IndexFlatL2(EMBEDDING_DIM)
            # nlist = 4 (small number for small local collections)
            faiss_index = faiss.IndexIVFFlat(quantizer, EMBEDDING_DIM, 4, faiss.METRIC_L2)
            # Train with a dummy zero vector just to satisfy training for initialization
            dummy_data = np.random.random((5, EMBEDDING_DIM)).astype('float32')
            faiss_index.train(dummy_data)
            add_log("Initialized FAISS IndexIVFFlat (Inverted File Index with K-Means clustering).")
        else:
            faiss_index = faiss.IndexFlatL2(EMBEDDING_DIM)
            INDEX_TYPE = "FlatL2"
            add_log(f"Unknown index type '{index_type}'. Defaulted to IndexFlatL2.")
    except Exception as e:
        add_log(f"Failed to initialize FAISS index: {str(e)}", "ERROR")
        # Fallback to FlatL2
        faiss_index = faiss.IndexFlatL2(EMBEDDING_DIM)
        INDEX_TYPE = "FlatL2"

# -------------------------------------------------------------
# Core RAG Algorithms
# -------------------------------------------------------------

def split_text_recursive(text: str, chunk_size: int, chunk_overlap: int) -> List[str]:
    """
    Recursively splits text into chunks.
    Splits by double newline (paragraphs), single newline (lines), period/space (sentences), spaces (words).
    """
    separators = ["\n\n", "\n", ". ", " ", ""]
    
    def split_helper(txt: str, current_seps: List[str]) -> List[str]:
        if len(txt) <= chunk_size or not current_seps:
            return [txt] if txt.strip() else []
            
        sep = current_seps[0]
        remaining_seps = current_seps[1:]
        
        # Split by separator
        if sep == "":
            # Character backup
            parts = [txt[i:i+chunk_size] for i in range(0, len(txt), chunk_size - chunk_overlap)]
            return [p.strip() for p in parts if p.strip()]
        
        raw_parts = txt.split(sep)
        chunks = []
        current_chunk = ""
        
        for part in raw_parts:
            # If the part itself exceeds chunk size, split it with remaining separators
            if len(part) > chunk_size:
                # Add existing chunk first if it exists
                if current_chunk:
                    chunks.append(current_chunk.strip())
                    current_chunk = ""
                # Recursively split the oversized part
                sub_parts = split_helper(part, remaining_seps)
                chunks.extend(sub_parts)
            else:
                # Try combining with current chunk
                separator_to_add = sep if current_chunk else ""
                potential_chunk = current_chunk + separator_to_add + part
                
                if len(potential_chunk) <= chunk_size:
                    current_chunk = potential_chunk
                else:
                    if current_chunk:
                        chunks.append(current_chunk.strip())
                    # Handle overlap
                    if chunk_overlap > 0:
                        # Find overlapping content by taking end characters
                        overlap_start = max(0, len(current_chunk) - chunk_overlap)
                        current_chunk = current_chunk[overlap_start:] + separator_to_add + part
                    else:
                        current_chunk = part
        
        if current_chunk:
            chunks.append(current_chunk.strip())
            
        return [c for c in chunks if c]

    return split_helper(text, separators)

def parse_pdf(file_path: str) -> str:
    """Extracts raw text from a PDF file."""
    text_content = []
    try:
        with open(file_path, "rb") as f:
            reader = pypdf.PdfReader(f)
            for i, page in enumerate(reader.pages):
                page_text = page.extract_text()
                if page_text:
                    text_content.append(page_text)
        return "\n\n".join(text_content)
    except Exception as e:
        add_log(f"PDF extraction error: {str(e)}", "ERROR")
        raise e

# -------------------------------------------------------------
# Session Memory Store (using LangChain message history representation)
# -------------------------------------------------------------
session_histories: Dict[str, Any] = {}

def get_session_history(session_id: str):
    global session_histories
    if InMemoryChatMessageHistory is None:
        return None
    if session_id not in session_histories:
        session_histories[session_id] = InMemoryChatMessageHistory()
    return session_histories[session_id]

def format_chat_history_for_prompt(history) -> str:
    if history is None:
        return ""
    messages = history.messages
    formatted = []
    for msg in messages:
        if isinstance(msg, HumanMessage):
            formatted.append(f"User: {msg.content}")
        elif isinstance(msg, AIMessage):
            formatted.append(f"Model: {msg.content}")
    return "\n".join(formatted)

def reformulate_query(query: str, history, api_key: Optional[str], llm_provider: str) -> str:
    if history is None:
        return query
    messages = history.messages
    if not messages:
        return query

    if llm_provider == "mock" or not api_key:
        add_log("Using Local Synthesis (Mock) for query reformulation...")
        lower_query = query.lower()
        pronouns = [" it", " they", " this", " that", " these", " those", " he", " she", " them", " there", " here", " predict", " cause"]
        has_pronoun = any(p in lower_query or lower_query.startswith(p.strip()) for p in pronouns)
        if has_pronoun and len(messages) >= 2:
            last_msg = messages[-2].content  # User query of last turn
            words = [w for w in last_msg.replace(".", "").split() if len(w) > 4 and w.lower() not in ["about", "their", "there", "would", "could", "should"]]
            keyword = words[0] if words else "earthquake"
            reformulated = f"{query} (relating to {keyword})"
            add_log(f"Mock Reformulated Query: '{query}' -> '{reformulated}'")
            return reformulated
        return query

    try:
        add_log("Reformulating follow-up query using Gemini API and chat history...")
        client = genai.Client(api_key=api_key)
        
        history_str = ""
        for msg in messages:
            role = "User" if isinstance(msg, HumanMessage) else "Assistant"
            history_str += f"{role}: {msg.content}\n"
            
        prompt = f"""Given the following conversation history and a follow-up question, rewrite the follow-up question to be a standalone question (in English) that contains all necessary context from the conversation history, suitable for document retrieval. Do not answer the question, just return the reformulated question text and nothing else.

Conversation History:
{history_str}
Follow-up Question: {query}

Standalone Question:"""

        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=prompt
        )
        reformulated = response.text.strip()
        add_log(f"Gemini Reformulated Query: '{query}' -> '{reformulated}'")
        return reformulated
    except Exception as ex:
        add_log(f"Gemini query reformulation failed: {str(ex)}. Using original query.", "WARNING")
        return query

# -------------------------------------------------------------
# API Schemas
# -------------------------------------------------------------

class IngestTextRequest(BaseModel):
    title: str
    text: str
    chunk_size: int = 500
    chunk_overlap: int = 50
    index_type: str = "FlatL2"

class QueryRequest(BaseModel):
    query: str
    top_k: int = 3
    api_key: Optional[str] = None
    llm_provider: str = "mock"  # "mock" or "gemini"
    system_instruction: Optional[str] = None
    session_id: Optional[str] = "default"

# -------------------------------------------------------------
# Endpoint Routes
# -------------------------------------------------------------

@app.on_event("startup")
def startup_event():
    load_embedding_model()
    loaded = load_vector_db()
    if not loaded:
        init_faiss_index("FlatL2")
        auto_ingest_default_pdf()

@app.get("/api/logs")
def get_logs():
    return JSONResponse(content={"logs": system_logs})

@app.get("/api/config")
def get_config():
    return {
        "index_type": INDEX_TYPE,
        "total_chunks": faiss_index.ntotal if faiss_index else 0,
        "is_model_loaded": embedding_model is not None
    }

@app.post("/api/clear")
def clear_db():
    global faiss_index, chunk_metadata_store, vector_id_counter
    try:
        init_faiss_index(INDEX_TYPE)
        chunk_metadata_store.clear()
        vector_id_counter = 0
        
        # Remove persistence files
        if os.path.exists(FAISS_INDEX_PATH):
            os.remove(FAISS_INDEX_PATH)
        if os.path.exists(METADATA_PATH):
            os.remove(METADATA_PATH)
            
        add_log("Cleared Vector Database and document cache.")
        return {"status": "success", "message": "Vector Database cleared successfully."}
    except Exception as e:
        return {"status": "error", "message": str(e)}

@app.post("/api/ingest-text")
def ingest_text(req: IngestTextRequest):
    global vector_id_counter, faiss_index, embedding_model
    if not embedding_model:
        raise HTTPException(status_code=500, detail="Embedding model not loaded")
        
    try:
        add_log(f"--- Data Ingestion Stage ---")
        add_log(f"Source Document: {req.title} (Text Length: {len(req.text)} chars)")
        
        # 1. Re-initialize Index Type if requested and changed
        if req.index_type != INDEX_TYPE:
            add_log(f"Changing Vector DB Index from {INDEX_TYPE} to {req.index_type}...")
            # We rebuild database completely
            old_meta = list(chunk_metadata_store.values())
            init_faiss_index(req.index_type)
            chunk_metadata_store.clear()
            vector_id_counter = 0
            # Re-ingest previous items if any
            for item in old_meta:
                _process_and_add_chunk(item["text"], item["source"], req.chunk_size, req.chunk_overlap)
        
        # 2. Ingest current text
        chunks_added = _process_and_add_chunk(req.text, req.title, req.chunk_size, req.chunk_overlap)
        
        return {
            "status": "success",
            "message": f"Successfully ingested document '{req.title}' into {chunks_added} chunks.",
            "chunks_count": chunks_added,
            "total_chunks": faiss_index.ntotal
        }
    except Exception as e:
        add_log(f"Ingestion failed: {str(e)}", "ERROR")
        raise HTTPException(status_code=500, detail=str(e))

def _process_and_add_chunk(text: str, source: str, chunk_size: int, chunk_overlap: int) -> int:
    global vector_id_counter, faiss_index, embedding_model
    
    # Stage 2: Chunking
    add_log(f"--- Text Chunking Stage ---")
    add_log(f"Parameters: Size={chunk_size} chars, Overlap={chunk_overlap} chars")
    chunks = split_text_recursive(text, chunk_size, chunk_overlap)
    add_log(f"Generated {len(chunks)} chunks from text.")
    
    # Stage 3: Embedding & Stage 4: Indexing
    add_log(f"--- Embedding & Indexing Stage ---")
    for i, chunk in enumerate(chunks):
        add_log(f"Generating embedding for chunk {i+1}/{len(chunks)} (size: {len(chunk)} chars)...")
        # Embedding
        emb = embedding_model.encode([chunk])[0]
        emb_np = np.array([emb], dtype="float32")
        
        # FAISS Index storage
        faiss_index.add(emb_np)
        
        # Metadata Map
        vector_id = vector_id_counter
        chunk_metadata_store[vector_id] = {
            "text": chunk,
            "source": source,
            "chunk_index": i + 1,
            "total_chunks": len(chunks)
        }
        vector_id_counter += 1
        
    add_log(f"Successfully stored {len(chunks)} vectors in FAISS vector database. Total in Index: {faiss_index.ntotal}")
    save_vector_db()
    return len(chunks)

@app.post("/api/ingest-file")
async def ingest_file(
    file: UploadFile = File(...),
    chunk_size: int = Form(500),
    chunk_overlap: int = Form(50),
    index_type: str = Form("FlatL2")
):
    if not embedding_model:
        raise HTTPException(status_code=500, detail="Embedding model not loaded")
        
    temp_path = f"temp_{file.filename}"
    try:
        add_log(f"--- Data Ingestion Stage ---")
        add_log(f"Processing uploaded file: {file.filename}")
        
        # Save upload temporarily
        with open(temp_path, "wb") as buffer:
            buffer.write(await file.read())
            
        # Parse based on extension
        file_ext = os.path.splitext(file.filename)[1].lower()
        if file_ext == ".pdf":
            add_log("Parsing PDF structure and extracting text...")
            raw_text = parse_pdf(temp_path)
        else:
            # Txt, Markdown, etc.
            add_log("Reading raw text content...")
            with open(temp_path, "r", encoding="utf-8", errors="ignore") as f:
                raw_text = f.read()
                
        # Cleanup temp file
        if os.path.exists(temp_path):
            os.remove(temp_path)
            
        # Check index switch
        if index_type != INDEX_TYPE:
            add_log(f"Changing Vector DB Index from {INDEX_TYPE} to {index_type}...")
            old_meta = list(chunk_metadata_store.values())
            init_faiss_index(index_type)
            chunk_metadata_store.clear()
            global vector_id_counter
            vector_id_counter = 0
            for item in old_meta:
                _process_and_add_chunk(item["text"], item["source"], chunk_size, chunk_overlap)
                
        chunks_added = _process_and_add_chunk(raw_text, file.filename, chunk_size, chunk_overlap)
        return {
            "status": "success",
            "message": f"Successfully ingested file '{file.filename}' into {chunks_added} chunks.",
            "chunks_count": chunks_added,
            "total_chunks": faiss_index.ntotal
        }
    except Exception as e:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        add_log(f"File ingestion failed: {str(e)}", "ERROR")
        raise HTTPException(status_code=500, detail=str(e))

class RetrieveRequest(BaseModel):
    query: str
    top_k: int = 3

@app.post("/api/retrieve")
def retrieve_chunks(req: RetrieveRequest):
    global faiss_index, embedding_model, chunk_metadata_store
    
    if not embedding_model or not faiss_index:
        raise HTTPException(status_code=500, detail="RAG system not fully initialized")
        
    if faiss_index.ntotal == 0:
        return {
            "status": "empty",
            "query_embedding_preview": [],
            "query_embedding_dimension": 0,
            "retrieved_chunks": []
        }
        
    try:
        add_log(f"--- Query Retrieval Step (Standalone) ---")
        add_log(f"Query: \"{req.query}\"")
        
        # 1. Vectorize query
        add_log("Computing query vector embedding...")
        query_vector = embedding_model.encode([req.query])[0]
        query_vector_np = np.array([query_vector], dtype="float32")
        
        # 2. Similarity Search in FAISS
        top_k = min(req.top_k, faiss_index.ntotal)
        add_log(f"Searching FAISS index ({INDEX_TYPE}) for Top-{top_k} matching chunks...")
        D, I = faiss_index.search(query_vector_np, top_k)
        
        # 3. Retrieve chunks
        retrieved_chunks = []
        for i, idx in enumerate(I[0]):
            if idx != -1 and idx in chunk_metadata_store:
                distance = float(D[0][i])
                similarity_score = 1.0 / (1.0 + distance)
                chunk_data = chunk_metadata_store[idx]
                retrieved_chunks.append({
                    "id": int(idx),
                    "text": chunk_data["text"],
                    "source": chunk_data["source"],
                    "chunk_index": chunk_data["chunk_index"],
                    "total_chunks": chunk_data["total_chunks"],
                    "distance": distance,
                    "similarity": similarity_score
                })
                add_log(f"Retrieval Match {i+1}: Source='{chunk_data['source']}', Score={similarity_score:.4f} (L2 Distance={distance:.4f})")
                
        query_emb_preview = [float(v) for v in query_vector[:16]] # show first 16 dimensions
        
        return {
            "status": "success",
            "query": req.query,
            "query_embedding_preview": query_emb_preview,
            "query_embedding_dimension": len(query_vector),
            "retrieved_chunks": retrieved_chunks
        }
    except Exception as e:
        add_log(f"Retrieval failed: {str(e)}", "ERROR")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/query")
def run_query(req: QueryRequest):
    global faiss_index, embedding_model, chunk_metadata_store
    
    if not embedding_model or not faiss_index:
        raise HTTPException(status_code=500, detail="RAG system not fully initialized")
        
    if faiss_index.ntotal == 0:
        return {
            "status": "empty",
            "answer": "The vector database is empty. Please upload or paste some documents first so I can search for context!",
            "retrieved_chunks": []
        }
        
    try:
        session_id = req.session_id or "default"
        session_history = get_session_history(session_id)
        
        # 1. Query Reformulation Step using Chat History
        add_log(f"--- Query Processing & Reformulation Stage ---")
        add_log(f"Original User Query: \"{req.query}\"")
        
        search_query = reformulate_query(req.query, session_history, req.api_key, req.llm_provider)
        
        # 2. Vectorize the search query (reformulated or original)
        add_log("Computing query vector embedding...")
        query_vector = embedding_model.encode([search_query])[0]
        query_vector_np = np.array([query_vector], dtype="float32")
        
        # 3. Similarity Search in FAISS
        top_k = min(req.top_k, faiss_index.ntotal)
        add_log(f"Searching FAISS index ({INDEX_TYPE}) for Top-{top_k} matching chunks based on query: \"{search_query}\"...")
        D, I = faiss_index.search(query_vector_np, top_k)
        
        # 4. Retrieve chunks
        retrieved_chunks = []
        for i, idx in enumerate(I[0]):
            if idx != -1 and idx in chunk_metadata_store:
                distance = float(D[0][i])
                similarity_score = 1.0 / (1.0 + distance)
                
                chunk_data = chunk_metadata_store[idx]
                retrieved_chunks.append({
                    "id": int(idx),
                    "text": chunk_data["text"],
                    "source": chunk_data["source"],
                    "chunk_index": chunk_data["chunk_index"],
                    "total_chunks": chunk_data["total_chunks"],
                    "distance": distance,
                    "similarity": similarity_score
                })
                add_log(f"Match {i+1}: Source='{chunk_data['source']}', Score={similarity_score:.4f} (L2 Distance={distance:.4f})")
                
        # 5. Construct context block
        context_block = "\n\n".join([
            f"--- Source: {c['source']} (Part {c['chunk_index']}/{c['total_chunks']}) ---\n{c['text']}" 
            for c in retrieved_chunks
        ])
        
        # Format chat history for context injection
        chat_history_str = format_chat_history_for_prompt(session_history)
        history_injection = ""
        if chat_history_str:
            history_injection = f"\nRecent Chat History:\n{chat_history_str}\n"
        
        # 6. Compile Prompt
        system_prompt = req.system_instruction or "You are a helpful assistant. Use the provided context to answer the query accurately. If the answer cannot be determined from the context, state that you cannot find the answer in the provided documents."
        
        full_prompt = f"""System: {system_prompt}

Retrieved Grounding Context:
{context_block}
{history_injection}
User Query: {req.query}

Answer:"""
        
        # 7. LLM Generation
        answer_text = ""
        add_log(f"--- LLM Generation Stage ({req.llm_provider.upper()}) ---")
        
        history_list = []
        if session_history:
            for msg in session_history.messages:
                role = "user" if isinstance(msg, HumanMessage) else "model"
                history_list.append({"role": role, "content": msg.content})
                
        if req.llm_provider == "gemini":
            api_key = req.api_key or os.environ.get("GEMINI_API_KEY")
            if not api_key:
                add_log("Gemini API key missing. Falling back to Mock LLM...", "WARNING")
                answer_text = get_mock_response(req.query, retrieved_chunks, history_list)
            else:
                try:
                    add_log("Sending prompt + history + contexts to Gemini API...")
                    client = genai.Client(api_key=api_key)
                    response = client.models.generate_content(
                        model='gemini-2.5-flash',
                        contents=full_prompt
                    )
                    answer_text = response.text
                    add_log("Gemini response generated successfully.")
                except Exception as ex:
                    add_log(f"Gemini API execution error: {str(ex)}. Falling back to Mock LLM.", "ERROR")
                    answer_text = f"**[Gemini API Error - Mock Fallback Used]**\n\n" + get_mock_response(req.query, retrieved_chunks, history_list)
        else:
            # Mock LLM response
            add_log("Generating answer locally using context synthesis (Mock LLM)...")
            answer_text = get_mock_response(req.query, retrieved_chunks, history_list)
            
        # 8. Update Session History with current turn
        if session_history is not None:
            session_history.add_message(HumanMessage(content=req.query))
            session_history.add_message(AIMessage(content=answer_text))
            add_log(f"Conversation memory updated for session '{session_id}'. Total messages: {len(session_history.messages)}")
            
        return {
            "status": "success",
            "answer": answer_text,
            "retrieved_chunks": retrieved_chunks,
            "compiled_prompt": full_prompt,
            "reformulated_query": search_query,
            "session_id": session_id
        }
        
    except Exception as e:
        add_log(f"Query processing failed: {str(e)}", "ERROR")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/history")
def get_history(session_id: str = "default"):
    history = get_session_history(session_id)
    if history is None:
        return {"history": []}
    
    messages = []
    for msg in history.messages:
        role = "user" if isinstance(msg, HumanMessage) else "model"
        messages.append({"role": role, "content": msg.content})
    return {"history": messages}

@app.post("/api/history/clear")
def clear_history(session_id: str = "default"):
    history = get_session_history(session_id)
    if history is not None:
        history.clear()
        add_log(f"Cleared chat history for session '{session_id}'.")
        return {"status": "success", "message": f"History for session '{session_id}' cleared."}
    return {"status": "error", "message": "LangChain core history not loaded."}

def get_mock_response(query: str, chunks: List[Dict[str, Any]], history: Optional[List[Dict[str, str]]] = None) -> str:
    """Generates a synthetic grounded summary highlighting the retrieved chunks."""
    if not chunks:
        return "I could not find any relevant documents in the database to answer your query."
        
    summary = f"**[Local Synthesis Mode]** Here is the information retrieved from your documents:\n\n"
    for i, chunk in enumerate(chunks):
        summary += f"*   **From {chunk['source']} (Similarity: {chunk['similarity']:.2%}):** \n"
        # Extract first 2 sentences of the chunk for summary, or just a highlighted snippet
        text = chunk['text']
        sentences = text.replace('\n', ' ').split('. ')
        excerpt = ". ".join(sentences[:3])
        if len(sentences) > 3:
            excerpt += "..."
        summary += "    > \"" + excerpt + "\"\n\n"
        
    if history and len(history) > 0:
        summary += f"\n*(Note: Found {len(history)} previous message(s) in LangChain conversation memory. Used history-aware query reformulation for search retrieval.)*\n"
        
    summary += "*(Note: To get fully natural, synthesized sentences using LLM capabilities, toggle Gemini API mode in the sidebar and paste your Gemini API Key.)*"
    return summary

@app.get("/api/chunks")
def get_all_chunks():
    """Lists all stored chunks and metadata for the DB explorer."""
    global chunk_metadata_store, faiss_index
    
    chunks_list = []
    if faiss_index is None:
        return {"chunks": []}
        
    for idx, data in chunk_metadata_store.items():
        # Get raw vector values
        try:
            vector_data = faiss_index.reconstruct(idx)
            vector_preview = [float(v) for v in vector_data[:8]] # Show first 8 dimensions as preview
        except Exception:
            vector_preview = []
            
        chunks_list.append({
            "id": idx,
            "source": data["source"],
            "chunk_index": data["chunk_index"],
            "total_chunks": data["total_chunks"],
            "text": data["text"],
            "vector_preview": vector_preview,
            "vector_dimension": EMBEDDING_DIM
        })
        
    return {"chunks": chunks_list}

# Serve Frontend Pages
@app.get("/")
def get_index():
    return FileResponse("index.html")

@app.get("/style.css")
def get_style():
    return FileResponse("style.css")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="Perform a dry-run import check and exit")
    parser.add_argument("--host", default="127.0.0.1", help="Host interface")
    parser.add_argument("--port", type=int, default=8000, help="Port to run server on")
    args = parser.parse_args()
    
    if args.dry_run:
        print("Dry run checking imports and model initialization...")
        try:
            load_embedding_model()
            init_faiss_index("FlatL2")
            print("Import and dry run verification: SUCCESS")
            sys.exit(0)
        except Exception as err:
            print(f"Dry run verification: FAILED - {str(err)}")
            sys.exit(1)
            
    import uvicorn
    uvicorn.run("main:app", host=args.host, port=args.port, reload=True)
