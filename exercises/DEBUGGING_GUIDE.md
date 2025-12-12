# RAG System Debugging Guide

Complete troubleshooting reference for common issues.

---

## **ERROR 1: "No module named 'complete_rag_system'"**

### Symptoms:
```
ModuleNotFoundError: No module named 'complete_rag_system'
```

### Root Cause:
Python can't find your `src/` directory.

### Solutions:

**Solution A: Fix Python Path**
```python
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

# Now imports work
from complete_rag_system import RAGSystem
```

**Solution B: Check File Location**
```bash
# Verify your structure
ls src/complete_rag_system.py  # Should exist

# If running from exercises/
cd ../
python exercises/exercise_1.py
```

**Solution C: Install as Package**
```bash
# From project root
pip install -e .
```

---

## **ERROR 2: "OPENAI_API_KEY not set"**

### Symptoms:
```
❌ ERROR: OPENAI_API_KEY not set!
```

### Root Cause:
Environment variable not configured.

### Solutions:

**Solution A: Set in Terminal**
```bash
export OPENAI_API_KEY='sk-your-key-here'
python your_script.py
```

**Solution B: Set in Python**
```python
import os
os.environ['OPENAI_API_KEY'] = 'sk-your-key-here'
```

**Solution C: Use .env File**
```bash
# Create .env
echo "OPENAI_API_KEY=sk-your-key-here" > .env

# Load in Python
from dotenv import load_dotenv
load_dotenv()
```

**Verification:**
```python
import os
print(os.getenv('OPENAI_API_KEY')[:10])  # Should show 'sk-...'
```

---

## **ERROR 3: "No documents retrieved"**

### Symptoms:
```
Retrieved 0 documents for query
```
or
```
Answer: I don't have enough information...
```

### Root Cause:
Vector search isn't finding relevant documents.

### Debug Steps:

**Step 1: Verify Documents Indexed**
```python
stats = vector_store.get_stats()
print(f"Total documents: {stats['total_documents']}")
# Should be > 0
```

**Step 2: Check Similarity Scores**
```python
results = vector_store.search("your query", top_k=5)
for r in results:
    print(f"Score: {r.score:.3f} - {r.content[:100]}")

# Scores < 0.3 mean documents aren't relevant
```

**Step 3: Inspect Chunks**
```python
# Print first few chunks
for i, chunk in enumerate(chunks[:3]):
    print(f"\nChunk {i}:")
    print(chunk.content[:200])
```

### Solutions:

**Solution A: Chunks Too Large**
```python
# Reduce chunk size
processor = DocumentProcessor(
    chunk_size=500,  # Was 2000
    chunk_overlap=100
)
```

**Solution B: Query Too Specific**
```python
# Broaden your query
# Instead of: "What is the exact definition of RAG?"
# Try: "What is RAG?"
```

**Solution C: Wrong Domain**
```python
# Check if query matches your documents
# Querying about "Python" when docs are about "Climate"?
```

---

## **ERROR 4: "AttributeError: 'OpenAI' object has no attribute 'messages'"**

### Symptoms:
```python
AttributeError: 'OpenAI' object has no attribute 'messages'
```

### Root Cause:
Code is trying to use Anthropic API with OpenAI client.

### Solution:

**Check provider parameter:**
```python
# WRONG
rag = RAGSystem(
    vector_store=vector_store,
    llm_client=OpenAI(),
    model_name="gpt-4o-mini",
    llm_provider="anthropic"  # ❌ MISMATCH!
)

# CORRECT
rag = RAGSystem(
    vector_store=vector_store,
    llm_client=OpenAI(),
    model_name="gpt-4o-mini",
    llm_provider="openai"  # ✅ MATCHES CLIENT
)
```

**Verification:**
```python
# Check what you initialized
print(f"Client type: {type(llm_client)}")
print(f"Provider setting: {llm_provider}")
# Should match!
```

---

## **ERROR 5: "Answers are irrelevant or wrong"**

### Symptoms:
- Answer doesn't match question
- Answer contains made-up information
- No source citations

### Debug Steps:

**Step 1: Check Retrieval Quality**
```python
# See what was actually retrieved
response = rag_system.query("your question", top_k=3)

print("\nRetrieved documents:")
for i, source in enumerate(response.sources, 1):
    print(f"\n{i}. Score: {source.score:.3f}")
    print(f"   Content: {source.content[:200]}")
```

**Step 2: Verify Similarity Scores**
```python
# Good: > 0.7
# OK: 0.5 - 0.7
# Bad: < 0.5

if all(s.score < 0.5 for s in response.sources):
    print("⚠️ Poor retrieval - documents not relevant")
```

**Step 3: Check Prompt**
```python
# Inspect the actual prompt sent to LLM
prompt = rag_system._build_prompt(query, context_docs)
print(prompt)  # Is context clear? Instructions explicit?
```

### Solutions:

**Solution A: Improve Chunking**
```python
# Try different chunk size
processor = DocumentProcessor(
    chunk_size=800,  # Adjust based on your docs
    chunk_overlap=160
)
```

**Solution B: Strengthen Prompt**
```python
# In complete_rag_system.py, update _build_prompt:
prompt = f"""Answer using ONLY the context below. 
DO NOT use external knowledge.
CITE sources using [Document N].
If unsure, say "I don't have enough information."

CONTEXT:
{context_text}

QUESTION: {query}

ANSWER:"""
```

**Solution C: Increase retrieval_k**
```python
response = rag_system.query(query, top_k=5)  # Was 2
# More context might help
```

---

## **ERROR 6: "Slow performance (>5 seconds per query)"**

### Symptoms:
```
Latency: 5.8s
Latency: 6.2s
```

### Debug Steps:

**Profile where time is spent:**
```python
from datetime import datetime

start = datetime.now()
results = vector_store.search(query, top_k=3)
print(f"Retrieval: {(datetime.now() - start).total_seconds():.2f}s")

start = datetime.now()
response = llm_client.chat.completions.create(...)
print(f"LLM: {(datetime.now() - start).total_seconds():.2f}s")
```

### Solutions:

**Solution A: LLM is Slow (Most Common)**
```python
# Use faster model
rag = RAGSystem(
    ...
    model_name="gpt-3.5-turbo",  # Instead of gpt-4
)
```

**Solution B: Too Many Documents**
```python
# Reduce retrieval_k
response = rag.query(query, top_k=2)  # Was 10
```

**Solution C: Large Chunks**
```python
# Smaller chunks = less tokens sent to LLM
processor = DocumentProcessor(chunk_size=600)  # Was 1500
```

**Solution D: Network Issues**
```python
# Check your internet connection
# Try with timeout
import openai
openai.api_timeout = 30  # seconds
```

---

## **ERROR 7: "RAGSystem.__init__() got unexpected keyword argument"**

### Symptoms:
```
TypeError: RAGSystem.__init__() got an unexpected keyword argument 'llm_provider'
```

### Root Cause:
Using old version of complete_rag_system.py.

### Solution:

**Verify file is updated:**
```python
import inspect
from complete_rag_system import RAGSystem

sig = inspect.signature(RAGSystem.__init__)
params = list(sig.parameters.keys())
print("Parameters:", params)

# Should include: 'llm_provider'
if 'llm_provider' not in params:
    print("❌ You have an old version!")
```

**Fix: Replace file**
```bash
# Download updated version from GitHub
# Or copy from the artifacts provided earlier
```

**Nuclear option: Restart kernel**
```python
# In Jupyter
# Kernel -> Restart Kernel

# In Python
# Close terminal, reopen, rerun
```

---

## **ERROR 8: "ChromaDB connection errors"**

### Symptoms:
```
Error connecting to ChromaDB
sqlite3.OperationalError: unable to open database file
```

### Solutions:

**Solution A: Permissions**
```bash
# Check directory permissions
ls -la ./chroma_db

# Fix permissions
chmod 755 ./chroma_db
```

**Solution B: Directory Doesn't Exist**
```python
from pathlib import Path

db_path = Path("./chroma_db")
db_path.mkdir(parents=True, exist_ok=True)  # Create if missing

vector_store = ChromaVectorStore("my_collection", str(db_path))
```

**Solution C: Clean Restart**
```bash
# Delete and recreate
rm -rf ./chroma_db
mkdir ./chroma_db
```

---

## **ERROR 9: "Low confidence scores (<0.5)"**

### Symptoms:
```
Confidence: 0.32
Confidence: 0.28
```

### Meaning:
System isn't confident in its answers.

### Debug Steps:

**Check components:**
```python
response = rag_system.query("your question")

# Low confidence usually means:
print(f"Avg retrieval score: {response.metadata['avg_retrieval_score']}")
# ^ If this is low (<0.5), problem is retrieval

print(f"Retrieved {len(response.sources)} documents")
# ^ If 0, nothing was found
```

### Solutions:

**Solution A: Query Not Matching Documents**
```python
# Try more general query
# Instead of: "What's the 2024 Q3 revenue?"
# Try: "What is the revenue?"
```

**Solution B: Documents Not Indexed**
```python
stats = vector_store.get_stats()
if stats['total_documents'] == 0:
    print("❌ No documents indexed!")
    # Re-run indexing
```

**Solution C: Set Confidence Threshold**
```python
response = rag_system.query(query)

if response.confidence < 0.5:
    print("Low confidence - answer may be unreliable")
    print("Verify sources manually")
```

---

## **DEBUGGING WORKFLOW**

Use this systematic approach:

### Step 1: Isolate the Problem
```python
# Test each component individually

# 1. Document processing
chunks = processor.chunk_text(text)
print(f"Created {len(chunks)} chunks")  # Should be reasonable number

# 2. Vector store
vector_store.add_documents(docs)
stats = vector_store.get_stats()
print(f"Indexed: {stats}")  # Should show documents

# 3. Retrieval
results = vector_store.search(query, top_k=3)
print(f"Found {len(results)} results")  # Should find something

# 4. Full RAG
response = rag.query(query)
print(f"Answer: {response.answer}")  # Should make sense
```

### Step 2: Check Inputs
```python
# Verify what you're passing
print(f"Query: '{query}'")  # Is it clear?
print(f"Doc count: {len(documents)}")  # Do you have docs?
print(f"API key set: {bool(os.getenv('OPENAI_API_KEY'))}")  # Is key there?
```

### Step 3: Inspect Outputs
```python
# Look at intermediate results
print("\nChunk sample:")
print(chunks[0].content[:200])

print("\nRetrieval sample:")
print(f"Score: {results[0].score}")
print(f"Content: {results[0].content[:200]}")
```

### Step 4: Compare to Working Example
```python
# Run the demo script that works
python demos/01_intro_rag.py

# Compare your code to demo code
# What's different?
```

---

## **GETTING HELP**

If still stuck:

1. **Check error message carefully** - It usually tells you what's wrong
2. **Google the exact error** - Someone else has hit this
3. **Check GitHub Issues** - Known problems documented
4. **Ask in discussion forum** with:
   - Exact error message
   - Your code (relevant parts)
   - What you've tried
   - Python version, OS

---

## **PREVENTION TIPS**

Avoid issues:
```python
# 1. Always validate inputs
assert len(documents) > 0, "No documents provided"
assert query, "Query is empty"

# 2. Check return values
results = vector_store.search(query)
if not results:
    print("Warning: No results found")

# 3. Use try-except
try:
    response = rag.query(query)
except Exception as e:
    print(f"Error: {e}")
    # Handle gracefully

# 4. Log everything during development
import logging
logging.basicConfig(level=logging.DEBUG)
```

---

**Remember: Debugging is normal! Every developer does it. Be systematic, patient, and thorough.** 🐛✨