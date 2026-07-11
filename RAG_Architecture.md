# Retrieval-Augmented Generation (RAG) Architecture Documentation

Retrieval-Augmented Generation (RAG) is an architectural pattern that enhances the capabilities of Large Language Models (LLMs) by dynamically grounding them in external, authoritative knowledge bases. 

This document outlines the end-to-end architecture, from data ingestion to vector databases (with a focus on FAISS) and final response generation.

---

## 1. What is RAG?

While Large Language Models (LLMs) demonstrate remarkable reasoning and generation capabilities, they suffer from three fundamental limitations:
*   **Knowledge Cutoff:** Models are limited to the data available at the time of their training.
*   **Lack of Domain Specificity:** Models lack access to private, proprietary, or highly dynamic enterprise data.
*   **Hallucinations:** When faced with knowledge gaps, LLMs tend to generate plausible-sounding but factually incorrect assertions.

**RAG** solves these issues by decoupling the LLM's **parametric memory** (knowledge acquired during pre-training) from its **non-parametric memory** (external documents retrieved in real-time). Instead of relying solely on internal knowledge to answer a query, a RAG system retrieves relevant chunks of text from an indexed knowledge base and passes them as context along with the user's prompt to the LLM.

---

## 2. RAG Pipeline Diagram

The RAG workflow is divided into two distinct phases:
1.  **Offline Data Preparation (Ingestion, Chunking, Embedding, Indexing)**
2.  **Online Retrieval & Generation (Querying, Similarity Search, Prompt Construction, LLM Generation)**

```mermaid
flowchart TD
    %% Styling
    classDef Ingestion fill:#e3f2fd,stroke:#0d47a1,stroke-width:2px,color:#0d47a1;
    classDef Storage fill:#efebe9,stroke:#3e2723,stroke-width:2px,color:#3e2723;
    classDef Online fill:#e8f5e9,stroke:#1b5e20,stroke-width:2px,color:#1b5e20;
    classDef LLM fill:#fff3e0,stroke:#e65100,stroke-width:2px,color:#e65100;

    subgraph Phase1 [Phase 1: Offline Ingestion Pipeline]
        A[Raw Data Sources<br/>PDF, Markdown, HTML, TXT] --> B[Data Ingestion & Cleaning]:::Ingestion
        B --> C[Text Chunking<br/>Recursive/Semantic]:::Ingestion
        C --> D[Embedding Model<br/>e.g., text-embedding-3-small]:::Ingestion
        D --> E[(Vector Storage<br/>FAISS Index)]:::Storage
    end

    subgraph Phase2 [Phase 2: Online Query-Retrieval & Generation]
        User([User Query]) --> F[Query Embedding Generation]:::Online
        F --> G[Similarity Search]:::Online
        E -.->|Search Vectors| G
        G -->|Top-K Chunks| H[Context & Prompt Assembly]:::Online
        User -->|Query Text| H
        H -->|Context + Prompt| I[LLM Response Generation]:::LLM
        I --> Output([Grounded Response])
    end
```

---

## 3. The RAG Workflow: Step-by-Step Stage Details

### Stage 1: Data Ingestion
The ingestion stage is responsible for gathering data from disparate sources and converting it into a clean, unified text format.
*   **Sources:** PDFs, database exports, wiki pages (Confluence/Notion), API payloads, markdown files, and raw HTML.
*   **Processing & Parsing:** 
    *   Extracting raw text while stripping out boilerplate elements like navigation menus, ads, headers, and footers.
    *   OCR (Optical Character Recognition) for scanned files and images.
*   **Metadata Enrichment:** Attaching metadata fields (e.g., `document_source`, `author`, `creation_date`, `page_number`, `tags`) to downstream chunks. This allows for post-retrieval filtering and document attribution (citations).

### Stage 2: Text Chunking
LLMs have a finite context window, and embedding models operate optimally on smaller, semantically cohesive sequences.
*   **Chunk Size:** The maximum size of each text block (typically 256 to 1024 tokens).
*   **Chunk Overlap:** A small overlapping window (typically 10-20% of the chunk size) maintained between adjacent chunks to ensure semantic continuity and prevent split concepts at chunk boundaries.
*   **Strategies:**
    *   *Fixed-size Chunking:* Splits text at a set number of characters or tokens. Easy but structurally blind.
    *   *Recursive Character Chunking:* Splits by a hierarchy of separators (e.g., paragraphs `\n\n`, sentences `\n`, spaces ` `) to keep logically related text together.
    *   *Semantic Chunking:* Computes semantic differences between sentences and splits when a thematic shift occurs.

### Stage 3: Embedding Generation
Embedding models transform unstructured textual chunks into high-dimensional numerical vectors (dense embeddings) that capture semantic meaning.
*   **High-Dimensional Space:** Chunks are mapped to vectors in spaces with typical dimensions of 384 (smaller local models), 768, or 1536 (e.g., OpenAI models).
*   **Mathematical Alignment:** In this vector space, texts with similar meanings are positioned close to one another, regardless of whether they share the same keywords (e.g., "automobile" and "car" map close together).

### Stage 4: Vector Storage (FAISS)
Once embeddings are generated, they must be stored in a specialized database optimized for high-speed similarity searches. **FAISS** (Facebook AI Similarity Search) is a library developed by Meta for efficient similarity search and clustering of dense vectors.
*   **In-Memory Architecture:** FAISS is optimized to keep vectors in memory for rapid computation, with options to write indices to disk.
*   **FAISS Indexing Types:**
    *   *IndexFlatL2:* Exact, brute-force search calculating the L2 (Euclidean) distance between the query and all database vectors. Accurate but slows down linearly with large datasets ($O(N)$).
    *   *IndexIVFFlat (Inverted File Index):* Clusters the vector space into voronoi cells. At query time, only the closest centroid cells are searched, speeding up queries to sub-linear time ($O(\sqrt{N})$).
    *   *IndexHNSW (Hierarchical Navigable Small World):* A graph-based index that forms a multi-layer graph. Extremely fast search times ($O(\log N)$) at the cost of higher memory usage.

### Stage 5: Retrieval
When a user submits a query, the online retrieval process begins:
1.  **Query Vectorization:** The user query is converted into an embedding using the exact same embedding model used during indexing.
2.  **Vector Search:** The database searches the index using a distance metric:
    *   **Cosine Similarity:** Measures the cosine of the angle between vectors (scale-invariant, highly common).
    *   **L2 Distance (Euclidean):** Measures straight-line distance.
    *   **Inner Product (IP):** Measures dot product (optimal for normalized vectors).
3.  **Top-K Selection:** The database returns the top-$K$ nearest vectors (and their associated text chunks and metadata).
4.  **Reranking (Optional):** A secondary, more computationally expensive model (like a Cross-Encoder) evaluates the top-$K$ results to order them precisely by semantic relevance.

### Stage 6: LLM Response Generation
The retrieved context is combined with the user's original query into a structured system prompt.
*   **Prompt Construction:** The prompt instructs the LLM to act as a grounded answering assistant, utilizing *only* the retrieved context.
*   **Grounding Instruction:** E.g., *"Answer the query using only the provided context. If the answer cannot be found in the context, say 'I do not know'."*
*   **Inference:** The LLM processes the prompt, synthesizes the retrieved chunks, and generates a cohesive, factual response.

---

## 4. How the Components Work Together: The Query Lifecycle

To illustrate the synergy of these components, consider a user asking: **"What is the company policy on remote work allowance?"**

```
 [User Query] ---> (1) Embedding Model ---> [Query Vector (1536-dim)]
                                                    |
                                                    v
 [Top-K Chunks] <--- (3) Document Index <--- (2) FAISS Similarity Search
       |
       +--> (4) Prompt Assembler (Combines Query + Chunks)
                     |
                     v
             [Structured Prompt] ---> (5) LLM Inference ---> [Grounded Response]
```

1.  **Embedding Model Alignment:** The user query is converted into a vector. Because the embedding model is identical to the one used for the database, the query vector is projected into the same semantic vector space.
2.  **FAISS Vector Selection:** FAISS uses its index structure (e.g., HNSW graph navigation) to rapidly scan millions of stored vectors. It determines which vectors are mathematically closest to the query vector.
3.  **Context Reconstruction:** FAISS retrieves the text metadata associated with the top-K vectors (e.g., Page 4 and Page 12 of the Employee Handbook).
4.  **Prompt Assembly:** The prompt assembler constructs a single context payload:
    ```text
    Context:
    [Chunk 1] "Employees working remotely are entitled to a $50/month home internet stipend."
    [Chunk 2] "Remote work equipment, including monitors and keyboards, can be reimbursed up to $300."

    Query:
    What is the company policy on remote work allowance?
    ```
5.  **LLM Generation:** The LLM receives this prompt. Instead of relying on general knowledge, it reads the explicit constraints in the context, formats the facts, and replies:
    > "Under the company's remote work policy, you are entitled to a monthly home internet stipend of $50, and you can claim a one-time reimbursement of up to $300 for remote office equipment (such as monitors and keyboards)."

---

## 5. RAG Workflow Pseudo-Code

Here is a Python-like pseudo-code detailing the entire RAG pipeline execution:

```python
import numpy as np
import faiss
from typing import List, Dict, Any

# Mock Interfaces for external components
class EmbeddingModel:
    def get_embedding(self, text: str) -> List[float]:
        # Connects to OpenAI, Cohere, or local SentenceTransformers
        return [0.1] * 1536  # Mock 1536-dimensional vector

class LargeLanguageModel:
    def generate(self, prompt: str) -> str:
        # Calls the LLM inference engine
        return "Generated response based on context."

# -------------------------------------------------------------
# PHASE 1: Offline Ingestion & Indexing Pipeline
# -------------------------------------------------------------
class IngestionPipeline:
    def __init__(self, embedding_model: EmbeddingModel, chunk_size: int = 500, overlap: int = 50):
        self.embedding_model = embedding_model
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.documents_metadata: Dict[int, Dict[str, Any]] = {}
        
        # Initialize FAISS Index: IndexFlatL2 (Euclidean distance search) for 1536-dim vectors
        self.dimension = 1536
        self.index = faiss.IndexFlatL2(self.dimension)

    def _split_into_chunks(self, document_text: str) -> List[str]:
        """Splits raw text into overlapping semantic blocks recursively."""
        chunks = []
        start = 0
        text_length = len(document_text)
        
        while start < text_length:
            end = min(start + self.chunk_size, text_length)
            chunks.append(document_text[start:end])
            start += (self.chunk_size - self.overlap)
        return chunks

    def ingest_document(self, document_id: str, raw_text: str, source_metadata: Dict[str, Any]):
        """Runs chunking, embedding, and pushes vectors into FAISS."""
        # 1. Chunking
        chunks = self._split_into_chunks(raw_text)
        
        for chunk in chunks:
            # 2. Embedding Generation
            vector = self.embedding_model.get_embedding(chunk)
            vector_np = np.array([vector], dtype=np.float32)
            
            # 3. Vector Storage in FAISS
            self.index.add(vector_np)
            
            # Save metadata mapping vector index to the text block
            vector_id = self.index.ntotal - 1
            self.documents_metadata[vector_id] = {
                "document_id": document_id,
                "text": chunk,
                "metadata": source_metadata
            }

# -------------------------------------------------------------
# PHASE 2: Online Query-Retrieval & Generation Pipeline
# -------------------------------------------------------------
class RAGSystem:
    def __init__(self, pipeline: IngestionPipeline, llm: LargeLanguageModel):
        self.pipeline = pipeline
        self.llm = llm

    def answer_query(self, user_query: str, top_k: int = 3) -> str:
        """Retrieves contexts from FAISS, constructs a prompt, and generates grounded answer."""
        # 1. Vectorize the User Query
        query_vector = self.pipeline.embedding_model.get_embedding(user_query)
        query_vector_np = np.array([query_vector], dtype=np.float32)

        # 2. Similarity Search using FAISS Index
        # D: distances array, I: indices of the nearest neighbors in the dataset
        D, I = self.pipeline.index.search(query_vector_np, top_k)

        # 3. Reconstruct Context from retrieved metadata
        retrieved_contexts = []
        for idx in I[0]:
            if idx != -1 and idx in self.pipeline.documents_metadata:
                doc_info = self.pipeline.documents_metadata[idx]
                retrieved_contexts.append(doc_info["text"])

        # Combine retrieved contexts
        context_block = "\n---\n".join(retrieved_contexts)

        # 4. Formulate the Grounded Prompt
        prompt = f"""
You are a helpful assistant. Answer the user query using only the provided context.
If the answer is not contained in the context, respond with "I cannot find the answer in the provided documents."

Retrieved Context:
{context_block}

User Query:
{user_query}

Answer:
"""
        # 5. Generate Grounded Response via LLM
        response = self.llm.generate(prompt)
        return response
```
