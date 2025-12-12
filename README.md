# Production-Ready RAG Systems: Complete Tutorial 🤖

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![OpenAI](https://img.shields.io/badge/OpenAI-GPT--4o-412991.svg)](https://openai.com/)

> Learn to build Retrieval-Augmented Generation systems from scratch with production-ready code, interactive demos, and hands-on exercises.

**Built for:** INFO 7390 - Advanced Data Science & Architecture | Northeastern University

📺 Demo https://northeastern-my.sharepoint.com/:v:/g/personal/gandhi_di_northeastern_edu/IQBm4QCj6OYeR59yk3xUV9BJAQ4j8IRblrFiZFqQJfVNZNg?e=n1pyty&nav=eyJyZWZlcnJhbEluZm8iOnsicmVmZXJyYWxBcHAiOiJTdHJlYW1XZWJBcHAiLCJyZWZlcnJhbFZpZXciOiJTaGFyZURpYWxvZy1MaW5rIiwicmVmZXJyYWxBcHBQbGF0Zm9ybSI6IldlYiIsInJlZmVycmFsTW9kZSI6InZpZXcifX0%3D!

---

## 🎯 What You'll Learn

By completing this tutorial, you'll be able to:

* ✅ **Build complete RAG pipelines** from document processing to answer generation
* ✅ **Implement semantic search** using vector databases and embeddings
* ✅ **Integrate with LLMs** (OpenAI GPT-4o, Anthropic Claude)
* ✅ **Evaluate system quality** using Precision, Recall, and Confidence metrics
* ✅ **Optimize for production** - cost, latency, and accuracy trade-offs
* ✅ **Debug common issues** systematically

**No prior RAG experience needed!** Just Python basics and an API key.

---

## 🚀 Quick Start (5 Minutes)

### Prerequisites

* Python 3.8 or higher
* OpenAI API key ([get one free here](https://platform.openai.com/api-keys))

### Installation

```bash
# 1. Clone repository
git clone https://github.com/diya02327/INFO7390-Teaching-Data-Science-Concepts.git
cd INFO7390-Teaching-Data-Science-Concepts

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure API key
cp .env.example .env
# Edit .env and add: OPENAI_API_KEY=sk-your-key-here

# 5. Test setup
python test_env_setup.py

# 6. Run first demo
python run_demo.py
```

### Expected Output

```
🚀 RAG System Demo
✅ API key loaded from .env
📦 Initializing components...
✅ RAG system ready!

📄 Adding sample document...
✅ Document indexed

🔍 Testing query...

📝 Answer:
RAG (Retrieval-Augmented Generation) is a powerful AI technique that
combines information retrieval with text generation [Document 1]...

🎯 Confidence: 64%
⏱️  Latency: 1.98s
```

**🎉 If you see this, you're ready to go!**

---

## 📚 What's Inside

### Core Implementation (`src/`)

| Module                   | Purpose                | Key Features                                            |
| ------------------------ | ---------------------- | ------------------------------------------------------- |
| `document_processor.py`  | Load & chunk documents | Multiple strategies, overlap support, metadata tracking |
| `vector_store.py`        | Semantic search        | ChromaDB & FAISS support, batch operations              |
| `complete_rag_system.py` | RAG orchestration      | Multi-provider (OpenAI/Anthropic), metrics tracking     |
| `evaluation.py`          | Quality metrics        | Precision, Recall, MRR, NDCG, semantic similarity       |
| `config.py`              | Centralized settings   | Easy parameter tuning                                   |

### Interactive Demos (`demos/`)

```bash
python demos/01_intro_rag.py
python demos/02_document_processing.py
python demos/03_evaluation.py
```

### Hands-On Exercises (`exercises/`)

| Exercise | Topic                 | Time   | Difficulty      | Goal                       |
| -------- | --------------------- | ------ | --------------- | -------------------------- |
| 1        | Basic RAG Pipeline    | 30 min | ⭐ Beginner      | Build end-to-end system    |
| 2        | Chunking Optimization | 45 min | ⭐⭐ Intermediate | Achieve Precision@3 > 0.75 |
| 3        | Evaluation Framework  | 60 min | ⭐⭐⭐ Advanced    | Automated testing suite    |

---

## 🏗️ Architecture

```
User Query
    ↓
Vector Search (ChromaDB)
    ↓
Prompt Builder
    ↓
LLM (GPT-4o-mini)
    ↓
Answer + Sources + Confidence
```

---

## 🛠️ Usage Examples

### Basic Usage

```python
from vector_store import ChromaVectorStore
from complete_rag_system import RAGSystem
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

vector_store = ChromaVectorStore("my_docs", "./db")
rag = RAGSystem(
    vector_store=vector_store,
    llm_client=OpenAI(),
    model_name="gpt-4o-mini",
    llm_provider="openai"
)

vector_store.add_documents([
    {"id": "doc1", "content": "Your document text here...", "metadata": {"source": "file.pdf"}}
])

response = rag.query("Your question?")
print(response.answer)
```

---

## 📁 Project Structure

```
rag-tutorial/
├── src/
├── demos/
├── exercises/
├── docs/
├── app.py
├── requirements.txt
├── .env.example
└── README.md
```

---

## 📝 License

MIT License — free to use, modify, and distribute.

---

## 📧 Contact

**Author:** Diya Gandhi
**Course:** INFO 7390 – Advanced Data Science & Architecture
**Institution:** Northeastern University

---

**Last Updated:** December 2025
**Version:** 1.0.0
