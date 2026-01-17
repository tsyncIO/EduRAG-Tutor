# 🧮 EduRAG-Tutor: Math RAG Chatbot

A modern, curriculum-grounded mathematics chatbot using **RAG (Retrieval-Augmented Generation)**. Built with FastAPI, LangChain, ChromaDB, and LiteLLM. Designed for primary school students to learn math concepts interactively.

---

## 📋 Table of Contents

1. [Overview](#overview)
2. [Architecture & Design](#architecture--design)
3. [Project Structure](#project-structure)
4. [What Gets Pushed to GitHub](#what-gets-pushed-to-github)
5. [Quick Start for New Users](#quick-start-for-new-users-after-cloning)
6. [Installation & Setup](#installation--setup)
7. [Configuration](#configuration)
8. [Running the Application](#running-the-application)
9. [How to Use](#how-to-use)
10. [API Reference](#api-reference)
11. [Troubleshooting](#troubleshooting)

---

## 🎯 Overview

**EduRAG-Tutor** is an educational math chatbot that combines:
- **RAG Architecture**: Retrieves relevant curriculum content and feeds it to the LLM
- **Curriculum-Grounded**: Answers are based ONLY on uploaded curriculum materials
- **Grade-Aware**: Tailors explanations to specific grade levels
- **Modern Stack**: FastAPI, LangChain, ChromaDB, Sentence Transformers, LiteLLM

### Key Features
✅ Hybrid retrieval (dense + sparse search)  
✅ Query expansion for better recall  
✅ Semantic chunking with overlap  
✅ Grade-level filtering  
✅ Step-by-step pedagogical explanations  
✅ Configurable LLM parameters  
✅ Local embeddings (no external API needed)  

---

## 🏗️ Architecture & Design

### **System Architecture**

```
┌─────────────────────────────────────────────────────────────┐
│                      Frontend (HTML/JS)                     │
│                    (http://ip:8000)                         │
└────────────────────────┬────────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────────┐
│                   FastAPI Web Server                        │
│                    (app/main.py)                            │
│  ┌──────────────┐  ┌──────────────┐  ┌─────────────────┐   │
│  │ /chat        │  │ /health      │  │ /docs           │   │
│  │ (POST)       │  │ (GET)        │  │ (Swagger UI)    │   │
│  └──────────────┘  └──────────────┘  └─────────────────┘   │
└────────────────────────┬────────────────────────────────────┘
                         │
        ┌────────────────┴────────────────┐
        ▼                                 ▼
┌───────────────────┐          ┌──────────────────┐
│ RAG Chain         │          │ LLM Wrapper      │
│ (chain.py)        │          │ (llm.py)         │
│ - Orchestrates    │          │ - LiteLLM client │
│ - Formats context │          │ - Calls LLM API  │
└────────┬──────────┘          └──────────────────┘
         │                            ▲
         ▼                            │
┌──────────────────────┐             │
│ Retriever            │             │
│ (retriever.py)       │             │
│ - Vector search      │             │
│ - Query expansion    │             │
│ - Score filtering    │             │
└────────┬─────────────┘             │
         │                            │
         ▼                            │
┌──────────────────────┐             │
│ ChromaDB Vector      │    LLM API  │
│ Store                │◄─────┤      │
│ (local/vector_store) │      │      │
│ - Indexed chunks     │      └──────┘
│ - Embeddings         │
└──────────────────────┘
         ▲
         │
┌────────┴──────────┐
│ Text Processing   │
│ (ingest.py)       │
│ - PDF loading     │
│ - Chunking        │
│ - Embedding       │
└───────────────────┘
```

### **Data Flow**

1. **Ingestion**: PDFs → Chunks → Embeddings → ChromaDB
2. **Query**: User question → Query expansion → Vector search → Filtering → Top-K chunks
3. **Generation**: Chunks → Context formatting → LLM prompt → Answer
4. **Response**: Answer + sources + metadata → User

### **Key Components**

| Component | File | Purpose |
|-----------|------|---------|
| **Web Server** | `app/main.py` | FastAPI routes, HTTP endpoints |
| **RAG Chain** | `app/rag/chain.py` | Orchestrates retrieval + generation |
| **Retriever** | `app/rag/retriever.py` | Vector search, query expansion |
| **Ingestion** | `app/rag/ingest.py` | PDF loading, chunking, embedding |
| **LLM Wrapper** | `app/llm.py` | LiteLLM client, API calls |
| **Config** | `app/config.py` | Settings management |
| **Prompts** | `app/prompts.py` | System prompts for LLM |

---

## 📁 Project Structure

```
EduRAG-Tutor/
├── app/                          # Main application
│   ├── main.py                   # FastAPI routes & endpoints
│   ├── config.py                 # Configuration & settings
│   ├── llm.py                    # LiteLLM wrapper
│   ├── prompts.py                # System prompts
│   └── rag/                      # RAG pipeline
│       ├── chain.py              # RAG orchestration
│       ├── retriever.py          # Vector search & retrieval
│       └── ingest.py             # Curriculum ingestion
├── data/
│   ├── curriculum/               # Curriculum PDFs (add your files here)
│   └── vector_store/             # ChromaDB persisted data
├── frontend/
│   └── index.html                # Web UI
├── .env                          # Environment variables
├── .env.example                  # Template for .env
├── requirements.txt              # Python dependencies
├── ingest.py                     # CLI for ingestion
└── README.md                     # This file
```

## 🚀 Quick Start for New Users (After Cloning)

### **Step 1: Clone the Repository**
```bash
git clone https://github.com/yourusername/EduRAG-Tutor.git
cd EduRAG-Tutor
```

### **Step 2: Create Virtual Environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### **Step 3: Install Dependencies**
```bash
pip install -r requirements.txt
```

### **Step 4: Configure Your Environment** ⚙️
```bash
# Copy the template
cp .env.example .env

# Edit .env with YOUR credentials
nano .env  # or use your favorite text editor
```

**Edit these values in `.env`:**
```env
LITELLM_API_KEY=sk-your-actual-api-key  # Your LiteLLM API key
LITELLM_BASE_URL=https://your-llm-endpoint.com/v1  # Your LLM server
```

### **Step 5: Add Curriculum Materials** 📚
```bash
# Create curriculum directory if needed
mkdir -p data/curriculum

# Copy your curriculum PDFs
cp /path/to/your/math_guide.pdf data/curriculum/
cp /path/to/your/algebra.pdf data/curriculum/

# Verify files were copied
ls -lah data/curriculum/
```

### **Step 6: Ingest Curriculum into Vector Store** 🧠
```bash
# Activate virtual environment (if not already active)
source venv/bin/activate

# Run ingestion
python ingest.py
```

Expected output:
```
Loading documents from ./data/curriculum/...
Loaded 2 docs from curriculum files
Split into X chunks
📊 INGESTION STATISTICS
==================================================
Total chunks: X
==================================================
✅ Ingestion complete!
Vector store saved to: ./data/vector_store/
```

✅ **Success Check:** `data/vector_store/` directory should now contain your indexed documents

### **Step 7: Start the Server** 🚀
```bash
# Make sure virtual environment is active
source venv/bin/activate

# Start the server on all interfaces (for VM access)
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Expected output:
```
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
INFO:     Application startup complete
```

⚠️ **If you see credential errors:**
- Verify `.env` file exists and is readable
- Check all three LITELLM variables are set (API_KEY, BASE_URL, MODEL)
- Confirm values don't have extra spaces or quotes

### **Step 8: Access the Application** 💻
Open your browser and navigate to:
- **Chat Interface**: http://localhost:8000
- **API Documentation**: http://localhost:8000/docs (Swagger UI - test endpoints here)
- **Health Check**: http://localhost:8000/health

**Quick API Test:**
```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "What is a logarithm?", "grade": 3}'
```

**Expected Response:**
```json
{
  "answer": "A logarithm is the mathematical inverse of exponential functions...",
  "sources": [
    {"content": "Page content here...", "page": 1}
  ]
}
```

🎉 **You're ready to go!**

---

## �🔧 Installation & Setup

### **Prerequisites**
- Python 3.10+
- pip or conda
- ~2GB disk space (for embeddings model + vector store)

### **Step 1: Clone & Navigate**
```bash
cd /data/EduRAG-Tutor
```

### **Step 2: Create Virtual Environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### **Step 3: Install Dependencies**
```bash
pip install -r requirements.txt
```

Required packages:
- `fastapi` - Web framework
- `uvicorn` - ASGI server
- `langchain` - RAG framework
- `langchain-text-splitters` - Text chunking
- `langchain-community` - LLM integrations
- `langchain-core` - Core abstractions
- `chromadb` - Vector database
- `sentence-transformers` - Embeddings model
- `litellm` - LLM gateway client
- `pydantic-settings` - Configuration management
- `pypdf` - PDF reading

### **Step 4: Setup Environment** ⚙️
```bash
# Copy example environment file
cp .env.example .env

# Edit .env with your configuration
nano .env
```

**CRITICAL - Configure these values in .env:**
- `LITELLM_API_KEY`: Your API key for the LLM gateway (get from your provider)
- `LITELLM_BASE_URL`: Your LLM server endpoint (e.g., https://your-server.com/v1)
- `LITELLM_MODEL`: Model name (e.g., llama3.1:70b)

⚠️ **Security Reminder:** Never commit `.env` to version control. The `.gitignore` automatically excludes it.

---

## ⚙️ Configuration

### **.env File Settings**

```env
# LiteLLM Configuration
LITELLM_API_KEY=sk-your-api-key-here      # Your LiteLLM API key
LITELLM_BASE_URL=https://your-llm-endpoint.com/v1  # Replace with your LLM server endpoint
LITELLM_MODEL=llama3.1:70b                 # Model name

# RAG Configuration
CHUNK_SIZE=300                 # Characters per chunk
CHUNK_OVERLAP=50               # Overlap between chunks
TOP_K=5                        # Number of retrieved chunks
SIMILARITY_THRESHOLD=0.3       # Distance threshold (lower = more results)

# App Configuration
HOST=127.0.0.1                 # Server host
PORT=8000                      # Server port
DEBUG=true                     # Debug mode

# Paths
VECTOR_STORE_PATH=./data/vector_store  # ChromaDB location
CURRICULUM_PATH=./data/curriculum      # Curriculum files location

# Embeddings
EMBEDDINGS_MODEL=sentence-transformers/all-MiniLM-L6-v2
```

### **Key Configuration Tuning**

| Parameter | Effect | Tuning |
|-----------|--------|--------|
| `CHUNK_SIZE` | Size of text chunks | ↑ for longer context, ↓ for specificity |
| `TOP_K` | Chunks retrieved | ↑ for more context, ↓ for speed |
| `SIMILARITY_THRESHOLD` | Search strictness | ↓ for more results, ↑ for quality |
| `LITELLM_API_KEY` | LLM access | Required for generation |

---

## 🚀 Running the Application

### **Phase 1: Ingest Curriculum**

Add your PDF files to `data/curriculum/` first:

```bash
# Copy curriculum materials
cp /path/to/algebra_cheat_sheet.pdf data/curriculum/

# Run ingestion
python ingest.py
```

Expected output:
```
Loading documents from ./data/curriculum/...
Loaded 1 docs from algebra_cheat_sheet.pdf
Split into 26 chunks
✅ Ingestion complete!
```

### **Phase 2: Start Server**

```bash
source venv/bin/activate
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Expected output:
```
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
INFO:     Application startup complete
```

### **Phase 3: Access Application**

- **Web UI**: http://10.0.0.5:8000
- **API Docs**: http://10.0.0.5:8000/docs
- **Health Check**: http://10.0.0.5:8000/health

---

## 📖 How to Use

### **Via Web Interface**

1. Open http://10.0.0.5:8000 in browser
2. Type your question in the chat box
3. Optionally select grade level
4. Click "Ask" or press Enter
5. View answer with sources

### **Via API**

```bash
curl -X POST http://10.0.0.5:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What are logarithms?",
    "grade": 3
  }'
```

### **Example Questions**

```
✅ "What are logarithms?"
✅ "Explain the factoring formula"
✅ "What is exponent properties?"
✅ "How do I solve exponential equations?"
```

---

## 🔌 API Reference

### **POST /chat**

Generate an answer to a question using RAG.

**Request:**
```json
{
  "question": "What are logarithms?",
  "grade": 3
}
```

**Response:**
```json
{
  "answer": "Logarithms are...",
  "sources": ["algebra_cheat_sheet.pdf"],
  "context_used": true,
  "model": "llama3.1:70b",
  "success": true,
  "error": null
}
```

### **GET /health**

Check if the system is ready.

**Response:**
```json
{
  "status": "healthy",
  "version": "1.0.0",
  "vector_store_loaded": true
}
```

### **GET /docs**

Interactive API documentation (Swagger UI).

---

## 🐛 Troubleshooting

### **Issue: "Address already in use"**
```bash
# Kill process on port 8000
fuser -k 8000/tcp
# or
pkill -f uvicorn

# Start server again
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

### **Issue: "No relevant curriculum found"**
- **Cause**: Similarity threshold too strict or chunks not relevant
- **Fix**: Lower `SIMILARITY_THRESHOLD` in `.env` (try 0.3 instead of 0.5)
- **Restart**: Stop and start the server

### **Issue: "Could not import rank_bm25"**
- **Fix**: Install it manually
```bash
pip install rank-bm25
```

### **Issue: Timeout errors**
```
httpx.ReadTimeout: Timeout on reading data from socket
```
- **Cause**: LLM server is slow or max_tokens too high
- **Fix**: 
  - Reduce `max_tokens` in `app/llm.py` (try 2048 instead of 4096)
  - Increase `timeout` to 60 seconds
  - Check LLM server status

### **Issue: "Vector store loaded with 0 chunks"**
- **Cause**: No PDFs in `data/curriculum/` or ingestion failed
- **Fix**: 
  1. Add PDFs to `data/curriculum/`
  2. Run `python ingest.py`
  3. Check for error messages
  4. Restart server

### **Issue: "Could not initialize BM25"**
- **Fix**: Install rank_bm25
```bash
pip install rank-bm25
```

---

## 📊 Performance Tuning

### **For Better Quality Answers**
- ↑ `TOP_K` to 8-10
- ↓ `SIMILARITY_THRESHOLD` to 0.2-0.3
- ↑ `max_tokens` in `llm.py`

### **For Faster Responses**
- ↓ `TOP_K` to 3-4
- ↑ `SIMILARITY_THRESHOLD` to 0.6-0.8
- ↓ `max_tokens` in `llm.py` to 1000

### **For Lower Memory Usage**
- ↓ `CHUNK_SIZE` to 200
- ↓ `TOP_K` to 3

---

## 📝 Adding More Curriculum

1. **Add PDF**: Copy your PDF to `data/curriculum/`
2. **Ingest**: Run `python ingest.py`
3. **Restart**: Kill and restart the server
4. **Test**: Ask questions about the new content

```bash
# Example
cp my_geometry_guide.pdf data/curriculum/
python ingest.py
pkill -f uvicorn
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

---

## 🛠️ Development

### **Project Dependencies Graph**
```
main.py
├── rag/chain.py
│   ├── rag/retriever.py
│   │   ├── chromadb
│   │   ├── langchain_community
│   │   └── sentence_transformers
│   └── llm.py
│       └── litellm
├── prompts.py
├── config.py
└── frontend/index.html
```

### **Extending the System**

**Add a new LLM provider:**
1. Edit `app/llm.py`
2. Modify `generate()` method to support new provider

**Add grade-aware filtering:**
1. Edit `data/curriculum/` filenames to include grade (e.g., `Grade3_Algebra.pdf`)
2. Update `app/rag/ingest.py` to extract grade from filename
3. Filter by grade in `/chat` endpoint

---

## 📄 License

This project is open source. Feel free to fork and modify!

---


### **For New Users / Clone Instructions**

1. Clone repository
2. Copy `.env.example` → `.env`
3. Edit `.env` and fill in your actual credentials
4. Your credentials stay local and never get pushed back



