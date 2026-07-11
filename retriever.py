import os
import sys
import argparse
import json
import numpy as np
import faiss
import pypdf
from sentence_transformers import SentenceTransformer

# Persistence Paths
DB_DIR = os.path.dirname(os.path.abspath(__file__))
FAISS_INDEX_PATH = os.path.join(DB_DIR, "faiss_index.bin")
METADATA_PATH = os.path.join(DB_DIR, "vector_metadata.json")
DEFAULT_PDF = os.path.join(DB_DIR, "earthquake_report.pdf")
EMBEDDING_DIM = 384

def parse_pdf(file_path: str) -> str:
    """Extracts raw text from a PDF file."""
    text_content = []
    with open(file_path, "rb") as f:
        reader = pypdf.PdfReader(f)
        for i, page in enumerate(reader.pages):
            page_text = page.extract_text()
            if page_text:
                text_content.append(page_text)
    return "\n\n".join(text_content)

def split_text_recursive(text: str, chunk_size: int, chunk_overlap: int):
    """Recursively splits text into chunks."""
    separators = ["\n\n", "\n", ". ", " ", ""]
    
    def split_helper(txt: str, current_seps):
        if len(txt) <= chunk_size or not current_seps:
            return [txt] if txt.strip() else []
            
        sep = current_seps[0]
        remaining_seps = current_seps[1:]
        
        if sep == "":
            parts = [txt[i:i+chunk_size] for i in range(0, len(txt), chunk_size - chunk_overlap)]
            return [p.strip() for p in parts if p.strip()]
        
        raw_parts = txt.split(sep)
        chunks = []
        current_chunk = ""
        
        for part in raw_parts:
            if len(part) > chunk_size:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                    current_chunk = ""
                sub_parts = split_helper(part, remaining_seps)
                chunks.extend(sub_parts)
            else:
                separator_to_add = sep if current_chunk else ""
                potential_chunk = current_chunk + separator_to_add + part
                
                if len(potential_chunk) <= chunk_size:
                    current_chunk = potential_chunk
                else:
                    if current_chunk:
                        chunks.append(current_chunk.strip())
                    if chunk_overlap > 0:
                        overlap_start = max(0, len(current_chunk) - chunk_overlap)
                        current_chunk = current_chunk[overlap_start:] + separator_to_add + part
                    else:
                        current_chunk = part
        
        if current_chunk:
            chunks.append(current_chunk.strip())
        return [c for c in chunks if c]

    return split_helper(text, separators)

def ingest_pdf_to_db(pdf_path: str):
    """Parses, chunks, embeds, and indexes the PDF file to FAISS on disk."""
    print(f"[*] Ingesting knowledge source PDF: {os.path.basename(pdf_path)}...")
    if not os.path.exists(pdf_path):
        print(f"[!] Error: Knowledge source PDF '{pdf_path}' not found.", file=sys.stderr)
        sys.exit(1)
        
    print("[*] Loading embedding model 'all-MiniLM-L6-v2'...")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    
    print("[*] Extracting text from PDF...")
    raw_text = parse_pdf(pdf_path)
    print(f"[*] Extracted {len(raw_text)} characters.")
    
    print("[*] Chunking text (size=500, overlap=50)...")
    chunks = split_text_recursive(raw_text, chunk_size=500, chunk_overlap=50)
    print(f"[*] Generated {len(chunks)} chunks.")
    
    index = faiss.IndexFlatL2(EMBEDDING_DIM)
    chunk_metadata_store = {}
    
    print("[*] Generating embeddings and building index...")
    for i, chunk in enumerate(chunks):
        emb = model.encode([chunk])[0]
        emb_np = np.array([emb], dtype="float32")
        index.add(emb_np)
        chunk_metadata_store[i] = {
            "text": chunk,
            "source": os.path.basename(pdf_path),
            "chunk_index": i + 1,
            "total_chunks": len(chunks)
        }
        
    print("[*] Saving FAISS index and metadata to disk...")
    faiss.write_index(index, FAISS_INDEX_PATH)
    metadata = {
        "index_type": "FlatL2",
        "vector_id_counter": len(chunks),
        "store": {str(k): v for k, v in chunk_metadata_store.items()}
    }
    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)
        
    print(f"[+] Ingestion completed successfully! Total indexed chunks: {index.ntotal}")
    return index, chunk_metadata_store, model

def main():
    parser = argparse.ArgumentParser(description="CLI tool to retrieve relevant chunks from a PDF vector database.")
    parser.add_argument("--query", type=str, required=True, help="The search query to match against the document.")
    parser.add_argument("--top-k", type=int, default=3, help="Number of chunks to retrieve (default: 3).")
    parser.add_argument("--pdf", type=str, default=DEFAULT_PDF, help="Path to PDF knowledge source.")
    args = parser.parse_args()
    
    index = None
    chunk_metadata_store = {}
    model = None
    
    # 1. Load database or ingest
    if os.path.exists(FAISS_INDEX_PATH) and os.path.exists(METADATA_PATH):
        print("[*] Loading FAISS index and metadata from disk...")
        try:
            index = faiss.read_index(FAISS_INDEX_PATH)
            with open(METADATA_PATH, "r", encoding="utf-8") as f:
                metadata = json.load(f)
            chunk_metadata_store = {int(k): v for k, v in metadata.get("store", {}).items()}
            print(f"[+] Loaded FAISS index with {index.ntotal} chunks.")
            
            print("[*] Loading embedding model 'all-MiniLM-L6-v2'...")
            model = SentenceTransformer("all-MiniLM-L6-v2")
        except Exception as e:
            print(f"[!] Error loading database from disk: {e}. Re-ingesting PDF...", file=sys.stderr)
            index, chunk_metadata_store, model = ingest_pdf_to_db(args.pdf)
    else:
        index, chunk_metadata_store, model = ingest_pdf_to_db(args.pdf)
        
    # 2. Run retrieval
    query = args.query.strip()
    top_k = min(args.top_k, index.ntotal)
    
    print(f"\n[*] Encoding search query: \"{query}\"...")
    query_vector = model.encode([query])[0]
    query_vector_np = np.array([query_vector], dtype="float32")
    
    print(f"[*] Query Embedding Preview (First 8 dims): {[round(float(v), 4) for v in query_vector[:8]]}")
    print(f"[*] Searching FAISS database for Top-{top_k} matches...")
    
    D, I = index.search(query_vector_np, top_k)
    
    print("\n" + "="*80)
    print(f"=== SEMANTIC RETRIEVAL RESULTS (Top-{top_k}) ===")
    print("="*80)
    
    for i, idx in enumerate(I[0]):
        if idx != -1 and idx in chunk_metadata_store:
            distance = float(D[0][i])
            similarity = 1.0 / (1.0 + distance)
            chunk = chunk_metadata_store[idx]
            
            print(f"\n[{i+1}] MATCH - Similarity Score: {similarity:.2%} (L2 Distance: {distance:.4f})")
            print(f"    Source: {chunk['source']} | Part {chunk['chunk_index']}/{chunk['total_chunks']}")
            print(f"    Vector ID: {idx}")
            print(f"    Content:")
            print(f"    ------------------------------------------------------------------------")
            lines = chunk['text'].strip().split("\n")
            for line in lines:
                print(f"    {line}")
            print(f"    ------------------------------------------------------------------------")
            
    print("="*80)

if __name__ == "__main__":
    main()
