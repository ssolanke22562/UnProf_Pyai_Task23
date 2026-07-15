import os
import sys

# Ensure stdout and stderr use UTF-8 to prevent encoding errors on Windows terminals
if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass
if hasattr(sys.stderr, 'reconfigure'):
    try:
        sys.stderr.reconfigure(encoding='utf-8')
    except Exception:
        pass

import argparse
import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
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

# Configure DB Dir and Path resolution relative to this file
DB_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(DB_DIR)

try:
    import retriever
except ImportError:
    # Handle manual path loading if necessary
    retriever = None

def get_api_key(args_key=None, allow_none=False):
    """Resolve Gemini API Key from args, environment, or user prompt."""
    if args_key:
        return args_key
        
    env_key = os.environ.get("GEMINI_API_KEY")
    if env_key:
        return env_key
        
    # If standard output is a terminal/TTY, ask the user interactively
    if sys.stdout.isatty():
        print("\n[!] Gemini API Key not found in arguments or GEMINI_API_KEY environment variable.")
        try:
            prompt_key = input("🔑 Please enter your Gemini API Key (or press Enter to run in Local Mock Synthesis mode): ").strip()
            if prompt_key:
                # Set it in env for duration of this run
                os.environ["GEMINI_API_KEY"] = prompt_key
                return prompt_key
            else:
                return None
        except (KeyboardInterrupt, EOFError):
            print("\n[!] Exiting...")
            sys.exit(1)
            
    if allow_none:
        return None
        
    print("\n[Error] Gemini API Key is required. Please set the GEMINI_API_KEY environment variable, pass it via --api-key, or run with --mock.", file=sys.stderr)
    sys.exit(1)

def load_or_ingest_db(pdf_path):
    """Loads the FAISS index and metadata. Ingests the PDF if not indexed yet."""
    # Ensure retriever module is loaded
    if not retriever:
        print("[!] Error: Could not import 'retriever.py' module.", file=sys.stderr)
        sys.exit(1)

    need_ingest = False
    
    # Check if files exist
    if not (os.path.exists(retriever.FAISS_INDEX_PATH) and os.path.exists(retriever.METADATA_PATH)):
        print("[*] Vector database not found. Starting initial document ingestion...")
        need_ingest = True
    else:
        # Check if the existing index corresponds to the requested PDF source
        try:
            with open(retriever.METADATA_PATH, "r", encoding="utf-8") as f:
                metadata = json.load(f)
            store = metadata.get("store", {})
            if store:
                # Check the first item to see its source file name
                first_item = next(iter(store.values()))
                indexed_source = first_item.get("source")
                requested_source = os.path.basename(pdf_path)
                if indexed_source != requested_source:
                    print(f"[*] Target PDF changed from '{indexed_source}' to '{requested_source}'. Re-ingesting...")
                    need_ingest = True
        except Exception:
            need_ingest = True
            
    if need_ingest:
        index, chunk_metadata_store, model = retriever.ingest_pdf_to_db(pdf_path)
        return index, chunk_metadata_store, model
        
    # Standard load
    print("[*] Loading FAISS index and metadata from disk...")
    index = faiss.read_index(retriever.FAISS_INDEX_PATH)
    with open(retriever.METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    chunk_metadata_store = {int(k): v for k, v in metadata.get("store", {}).items()}
    print(f"[+] Loaded FAISS index with {index.ntotal} chunks.")
    
    print("[*] Loading embedding model 'all-MiniLM-L6-v2'...")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    return index, chunk_metadata_store, model

def search_chunks(query, index, chunk_metadata_store, model, top_k):
    """Encode query and search FAISS database."""
    query = query.strip()
    top_k = min(top_k, index.ntotal)
    
    query_vector = model.encode([query])[0]
    query_vector_np = np.array([query_vector], dtype="float32")
    
    D, I = index.search(query_vector_np, top_k)
    
    retrieved_chunks = []
    for i, idx in enumerate(I[0]):
        if idx != -1 and idx in chunk_metadata_store:
            distance = float(D[0][i])
            similarity = 1.0 / (1.0 + distance)
            chunk = chunk_metadata_store[idx]
            retrieved_chunks.append({
                "text": chunk["text"],
                "source": chunk["source"],
                "chunk_index": chunk["chunk_index"],
                "total_chunks": chunk["total_chunks"],
                "similarity": similarity,
                "distance": distance
            })
    return retrieved_chunks

def generate_mock_answer(query, chunks):
    """Generates a synthetic grounded summary highlighting the retrieved chunks (Local Synthesis)."""
    if not chunks:
        return "I could not find any relevant documents in the database to answer your query.", ""
        
    summary = f"**[Local Synthesis Mode]** Here is the information retrieved from your documents:\n\n"
    for i, chunk in enumerate(chunks):
        summary += f"*   **From {chunk['source']} (Similarity: {chunk['similarity']:.2%}):** \n"
        text = chunk['text']
        sentences = text.replace('\n', ' ').split('. ')
        excerpt = ". ".join(sentences[:3])
        if len(sentences) > 3:
            excerpt += "..."
        summary += f"    > \"{excerpt}\"\n\n"
        
    summary += "*(Note: To get fully natural, synthesized sentences using LLM capabilities, pass your Gemini API Key.)*"
    return summary, ""

def generate_mock_answer_with_history(query, chunks, history_list):
    """Generates a synthetic grounded summary highlighting the retrieved chunks and history context."""
    if not chunks:
        return "I could not find any relevant documents in the database to answer your query.", ""
        
    summary = f"**[Local Synthesis with Memory]** Here is the information retrieved from your documents:\n\n"
    for i, chunk in enumerate(chunks):
        summary += f"*   **From {chunk['source']} (Similarity: {chunk['similarity']:.2%}):** \n"
        text = chunk['text']
        sentences = text.replace('\n', ' ').split('. ')
        excerpt = ". ".join(sentences[:3])
        if len(sentences) > 3:
            excerpt += "..."
        summary += f"    > \"{excerpt}\"\n\n"
        
    if history_list and len(history_list) > 0:
        summary += f"*(Note: Used history-aware reformulation of follow-up query with {len(history_list)} previous turns stored in LangChain chat history.)*\n\n"
        
    summary += "*(Note: To get fully natural, synthesized sentences using LLM capabilities, pass your Gemini API Key.)*"
    return summary, ""

def reformulate_query_cli(query, history, api_key, is_mock):
    if not history or not history.messages:
        return query
        
    if is_mock or not api_key:
        lower_query = query.lower()
        pronouns = [" it", " they", " this", " that", " these", " those", " he", " she", " them", " there", " here", " predict", " cause"]
        has_pronoun = any(p in lower_query or lower_query.startswith(p.strip()) for p in pronouns)
        if has_pronoun and len(history.messages) >= 2:
            last_msg = history.messages[-2].content
            words = [w for w in last_msg.replace(".", "").split() if len(w) > 4 and w.lower() not in ["about", "their", "there", "would", "could", "should"]]
            keyword = words[0] if words else "earthquake"
            reformulated = f"{query} (relating to {keyword})"
            print(f"[*] (Mock Memory) Reformulated follow-up query: \"{reformulated}\"")
            return reformulated
        return query
        
    try:
        client = genai.Client(api_key=api_key)
        history_str = ""
        for msg in history.messages:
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
        print(f"[*] (Gemini Memory) Reformulated follow-up query: \"{reformulated}\"")
        return reformulated
    except Exception as e:
        print(f"[!] Warning: Query reformulation failed: {e}. Using original query.")
        return query

def generate_answer(query, chunks, api_key, history=None):
    """Call Gemini API with grounded context, chat history, and user query."""
    if not api_key:
        history_list = []
        if history:
            for msg in history.messages:
                role = "user" if isinstance(msg, HumanMessage) else "model"
                history_list.append({"role": role, "content": msg.content})
        return generate_mock_answer_with_history(query, chunks, history_list)

    context_block = "\n\n".join([
        f"--- Source: {c['source']} (Part {c['chunk_index']}/{c['total_chunks']}) ---\n{c['text']}" 
        for c in chunks
    ])
    
    # Format chat history for prompt
    history_str = ""
    if history:
        for msg in history.messages:
            role = "User" if isinstance(msg, HumanMessage) else "Model"
            history_str += f"{role}: {msg.content}\n"
            
    history_injection = ""
    if history_str:
        history_injection = f"\nRecent Chat History:\n{history_str}\n"

    system_prompt = (
        "You are an expert Q&A system that generates accurate answers strictly based on the provided document contexts.\n"
        "If the provided context does not contain enough information to answer the question, clearly state that the "
        "answer is not present in the document. Do not make up facts or use outside knowledge not mentioned in the context."
    )
    
    full_prompt = f"""System: {system_prompt}

Retrieved Grounding Context:
{context_block}
{history_injection}
User Query: {query}

Answer:"""
    
    print("[*] Connecting to Gemini LLM for answer generation...")
    try:
        client = genai.Client(api_key=api_key)
        # Use gemini-2.5-flash as the standard fast response model
        response = client.models.generate_content(
            model='gemini-2.5-flash',
            contents=full_prompt
        )
        return response.text, full_prompt
    except Exception as e:
        print(f"[!] Error calling Gemini API: {e}", file=sys.stderr)
        print("[*] Falling back to Local Synthesis...")
        history_list = []
        if history:
            for msg in history.messages:
                role = "user" if isinstance(msg, HumanMessage) else "model"
                history_list.append({"role": role, "content": msg.content})
        mock_ans, _ = generate_mock_answer_with_history(query, chunks, history_list)
        return f"**[Gemini API Error - Mock Fallback Used]**\n\n" + mock_ans, full_prompt

def display_results(query, chunks, answer):
    """Render retrieval results and Gemini answer beautifully in CLI."""
    print("\n" + "="*80)
    print("🔍 RETRIEVED GROUNDING CONTEXT CHUNKS")
    print("="*80)
    
    for i, chunk in enumerate(chunks):
        print(f"\n[{i+1}] Source: {chunk['source']} | Part {chunk['chunk_index']}/{chunk['total_chunks']}")
        print(f"    Similarity Score: {chunk['similarity']:.2%} (L2 Distance: {chunk['distance']:.4f})")
        print(f"    ------------------------------------------------------------------------")
        lines = chunk['text'].strip().split("\n")
        for line in lines:
            print(f"    {line}")
        print(f"    ------------------------------------------------------------------------")
        
    print("\n" + "="*80)
    print("🤖 GEMINI ANSWER")
    print("="*80)
    if answer:
        print(answer.strip())
    else:
        print("[Error] Failed to generate answer.")
    print("="*80 + "\n")

def run_cli():
    parser = argparse.ArgumentParser(description="Document-based Q&A CLI Tool using FAISS and Gemini LLM.")
    parser.add_argument("--query", type=str, help="The query/question to answer.")
    parser.add_argument("--interactive", "-i", action="store_true", help="Run in interactive Q&A session mode.")
    parser.add_argument("--top-k", type=int, default=3, help="Number of context chunks to retrieve (default: 3).")
    parser.add_argument("--pdf", type=str, default=retriever.DEFAULT_PDF if retriever else "earthquake_report.pdf", help="Path to PDF knowledge source.")
    parser.add_argument("--api-key", type=str, help="Gemini API Key.")
    parser.add_argument("--mock", action="store_true", help="Force local mock synthesis (no Gemini API calls).")
    args = parser.parse_args()
    
    if not args.query and not args.interactive:
        print("[!] Either --query or --interactive must be provided.", file=sys.stderr)
        parser.print_help()
        sys.exit(1)
        
    # Resolve API key
    if args.mock:
        api_key = None
    else:
        # Allow None if the user runs in interactive shell or explicitly sets --mock later
        api_key = get_api_key(args.api_key, allow_none=True)
    
    # Load database
    index, chunk_metadata_store, model = load_or_ingest_db(args.pdf)
    
    if args.interactive:
        print("\n" + "*"*80)
        print("🌟 Welcome to the Document-based Q&A Interactive CLI Session!")
        print(f"📄 Target Document: {os.path.basename(args.pdf)}")
        print(f"🤖 LLM Mode: {'Local Synthesis (Mock)' if not api_key else 'Gemini API'}")
        print("💡 Type 'exit' or 'quit' to end the session.")
        print("*"*80 + "\n")
        
        session_history = InMemoryChatMessageHistory() if InMemoryChatMessageHistory else None
        
        while True:
            try:
                query = input("❓ Question: ").strip()
                if not query:
                    continue
                if query.lower() in ("exit", "quit"):
                    print("Goodbye!")
                    break
                    
                print(f"[*] Processing query: \"{query}\"...")
                
                # 1. Query Reformulation step using chat history
                search_query = reformulate_query_cli(query, session_history, api_key, args.mock)
                
                # 2. Retrieval step
                chunks = search_chunks(search_query, index, chunk_metadata_store, model, args.top_k)
                if not chunks:
                    print("[!] No matching document chunks found in index.")
                    continue
                    
                # 3. Context-aware generation step
                answer, _ = generate_answer(query, chunks, api_key, session_history)
                
                # 4. Save turn to memory
                if session_history is not None:
                    session_history.add_message(HumanMessage(content=query))
                    session_history.add_message(AIMessage(content=answer))
                    
                display_results(query, chunks, answer)
            except (KeyboardInterrupt, EOFError):
                print("\nGoodbye!")
                break
    else:
        print(f"[*] Processing query: \"{args.query}\"...")
        chunks = search_chunks(args.query, index, chunk_metadata_store, model, args.top_k)
        if not chunks:
            print("[!] No matching document chunks found in index.", file=sys.stderr)
            sys.exit(1)
            
        answer, _ = generate_answer(args.query, chunks, api_key)
        display_results(args.query, chunks, answer)

if __name__ == "__main__":
    run_cli()
