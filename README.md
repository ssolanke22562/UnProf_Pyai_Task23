# RAG Architecture Playground & Verifier

An interactive, full-stack playground designed to visualize, debug, and learn the mechanics of **Retrieval-Augmented Generation (RAG)**. This tool lets you ingest custom documents (PDF, TXT, MD), view how text chunking and embeddings are generated, search and explore a vector database in real-time, and run grounded query responses using local mock synthesis or the Gemini API.

---

## 🌟 Key Features

- **End-to-End RAG Ingest & Query Pipeline**: Upload files (`.pdf`, `.txt`, `.md`) or paste raw text, automatically split them into overlapping chunks, generate dense vector embeddings, index them, and query them.
- **Interactive FAISS Vector DB Explorer**: Browse the contents of your local vector database, view individual chunk texts, and inspect vector representations (first 8 dimensions previewed) along with their corresponding vector IDs and source attribution.
- **Dynamic FAISS Index Tuning**: Swap indexing algorithms on the fly:
  - **`IndexFlatL2`**: Exact brute-force L2 search.
  - **`IndexIVFFlat`**: Inverted File Index with K-Means clustering for sub-linear search.
  - **`IndexHNSW`**: Hierarchical Navigable Small World Graph search for high-speed logarithmic searches.
- **Live Pipeline Visualizer & Step-by-Step Logs**: Read granular, real-time logging of what happens at every stage of ingestion (parsing, chunking parameters, embedding generation) and retrieval (query encoding, similarity scoring, prompt assembly, and model completion).
- **Hybrid Generation Engine**:
  - **Mock LLM**: A structured local synthesis mode that summarizes facts from matching document chunks without external API dependencies.
  - **Gemini API**: Grounded generative AI responses using the `gemini-2.5-flash` model via the new `google-genai` SDK.

---

## 🏗️ System Architecture

The project consists of an offline data preparation pipeline and an online retrieval-generation loop:

```mermaid
flowchart TD
    %% Styling
    classDef Ingestion fill:#e3f2fd,stroke:#0d47a1,stroke-width:2px,color:#0d47a1;
    classDef Storage fill:#efebe9,stroke:#3e2723,stroke-width:2px,color:#3e2723;
    classDef Online fill:#e8f5e9,stroke:#1b5e20,stroke-width:2px,color:#1b5e20;
    classDef LLM fill:#fff3e0,stroke:#e65100,stroke-width:2px,color:#e65100;

    subgraph Preparation [Phase 1: Offline Ingestion Pipeline]
        A[Raw Files: PDF, TXT, MD] --> B[Data Parsing & Text Extraction]:::Ingestion
        B --> C[Recursive Character Chunking]:::Ingestion
        C --> D[Embedding Model: all-MiniLM-L6-v2]:::Ingestion
        D --> E[(FAISS Vector Storage)]:::Storage
    end

    subgraph QueryLoop [Phase 2: Online Retrieval & Generation]
        User([User Query]) --> F[Query Embedding Generator]:::Online
        F --> G[FAISS Similarity Search]:::Online
        E -.->|Lookup Vectors| G
        G -->|Top-K Matches & Similarity Scores| H[Prompt Assembly & Context Injection]:::Online
        User -->|Raw Query Text| H
        H -->|Grounded System Prompt| I[Gemini 2.5 Flash / Mock Synthesis]:::LLM
        I --> Output([Grounded Response])
    end
```

---

## 🛠️ Technology Stack

- **Backend Framework**: [FastAPI](https://fastapi.tiangolo.com/) (Python 3.8+)
- **Vector Database**: [FAISS (Facebook AI Similarity Search)](https://github.com/facebookresearch/faiss)
- **Embedding Model**: [Sentence-Transformers](https://sbert.net/) (`all-MiniLM-L6-v2`, 384-dimensional dense embeddings, local run)
- **LLM SDK**: [google-genai](https://github.com/google/generative-ai-python) (serving `gemini-2.5-flash`)
- **PDF Parser**: [pypdf](https://github.com/py-pdf/pypdf)
- **Frontend GUI**: Vanilla HTML5, CSS3 Grid/Flexbox, JavaScript (ES6+), FontAwesome Icons

---

## 🚀 Quick Start & Installation

### 1. Prerequisites
Make sure you have Python 3.8 or higher installed on your system.

### 2. Clone the Repository
```bash
git clone https://github.com/ssolanke22562/UnProf_Pyai_RAG-Architecture-Documentation.git
cd UnProf_Pyai_RAG-Architecture-Documentation
```

### 3. Set Up Virtual Environment
It is highly recommended to use a virtual environment:
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 4. Install Dependencies
```bash
pip install -r requirements.txt
```
*(Note: On first startup, the application will automatically download the `all-MiniLM-L6-v2` embedding model, which is approximately 90MB).*

### 5. Run the Application
Run the FastAPI development server:
```bash
python main.py
```
Or with custom ports/hosts:
```bash
python main.py --host 127.0.0.1 --port 8000
```
Open your browser and navigate to **`http://127.0.0.1:8000`** to access the playground.

---

## ⚙️ How It Works (RAG Retriever Core Concepts)

Today's implementation focuses specifically on the **RAG Retriever** component, isolating the query lifecycle and the similarity search mechanics:

### 1. Query Embeddings
When a user submits a query, it is not matched using traditional keyword searches (TF-IDF/BM25). Instead, the retriever:
- Uses `SentenceTransformer("all-MiniLM-L6-v2")` to compute a dense **384-dimensional vector representation** (embedding) of the query.
- This embedding maps the query's deep semantic meaning into a continuous vector space, allowing matching on synonyms, concepts, and intent rather than exact words.

### 2. FAISS Similarity Search
**FAISS** (Facebook AI Similarity Search) is Meta's library for highly optimized vector indexing and similarity lookups:
- The query embedding is passed as a query vector to the active FAISS index.
- FAISS calculates the mathematical distance between the query vector and all stored document chunk vectors.
- By default, **L2 distance (Euclidean distance)** is calculated:
  $$d(u, v) = \sqrt{\sum (u_i - v_i)^2}$$
- The system converts L2 distance into a normalized similarity percentage:
  $$\text{Similarity Score} = \frac{1}{1 + \text{L2\_Distance}}$$

### 3. Top-K Retrieval
Rather than returning the entire document pool, the retriever performs **Top-K Retrieval** (where $K=3$ by default) to fetch the top 3 chunks with the highest similarity scores.
- Restricting retrieval to $K=3$ ensures the most relevant contexts are isolated, keeping the final prompt within the LLM's context window limits and reducing noise.

---

## 🛠️ CLI Retriever Tool (`retriever.py`)

A standalone command-line interface is available to run query retrievals directly on your machine. The script automatically handles PDF ingestion, database serialization, query vectorization, and prints the Top-3 matching chunks.

### How to Run CLI Queries:
1. Ensure the default knowledge PDF `earthquake_report.pdf` is in the directory.
2. Activate your virtual environment and run:
   ```bash
   python retriever.py --query "What is tectonic plate movement?"
   ```
3. Customise the number of returned chunks using `--top-k`:
   ```bash
   python retriever.py --query "seismic activity in Japan" --top-k 5
   ```

---

## 📡 API Reference

The backend exposes several FastAPI REST endpoints:

- **`GET /`** - Serves the HTML frontend interface.
- **`GET /api/config`** - Returns current configuration parameters (Index Type, Total Indexed Chunks, Model Load status).
- **`GET /api/logs`** - Returns in-memory logs generated by ingestion/query processing.
- **`GET /api/chunks`** - Returns all stored chunks, vector dimension metadata, and vector previews.
- **`POST /api/ingest-text`** - Ingests a raw text string with custom parameters (saves to disk).
- **`POST /api/ingest-file`** - Multipart file upload (`.pdf`, `.txt`, `.md`) for ingestion (saves to disk).
- **`POST /api/retrieve`** - Standalone semantic retrieval query. Takes a text query and returns query embedding previews, search statistics, and the Top-K matching chunks along with L2 distances and similarity scores.
- **`POST /api/query`** - Runs query similarity search, prompt assembly, and generates grounded generative responses.
- **`POST /api/clear`** - Purges the FAISS index, metadata, and deletes persistence files from disk.

---

## 📄 License
This project is open-source and licensed under the MIT License.
