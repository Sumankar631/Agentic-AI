# Document Loading and Chunking

This folder contains `chunk strategies.ipynb`, a notebook for uploading a document, extracting its text, and comparing chunking strategies.

## Supported uploads

Upload one of the following formats using the notebook's file picker:

- **PDF** (`.pdf`): loaded page by page with LangChain's `PyPDFLoader`.
- **Markdown** (`.md`, `.markdown`): decoded as UTF-8.
- **Saved webpage** (`.html`, `.htm`): parsed into readable text; script, style, and noscript elements are discarded.

The notebook does not fetch webpage URLs. Scanned PDFs need OCR before their text can be extracted. The uploaded file is processed locally; the notebook does not send it to an external API.

## Setup and run

From the project root in PowerShell, activate the project environment and install the dependencies:

```powershell
.\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Open `Document Loaders & Splitters\chunk strategies.ipynb` in VS Code, select the project's Python environment as the notebook kernel, and run all cells from top to bottom. Choose a PDF, Markdown, or saved HTML file, then click **Process file**.

## Chunking strategies shown

The notebook applies these strategies to the uploaded text:

1. **Document/page-based** — keeps each PDF page as a chunk; a Markdown or HTML upload is one document.
2. **Fixed-size** — creates character-based chunks of 500 characters with 50 characters of overlap.
3. **Recursive** — uses LangChain's `RecursiveCharacterTextSplitter` with a 500-character target and 50-character overlap, preferring natural text boundaries.
4. **Semantic lexical proxy** — groups adjacent sentences using word overlap (Jaccard similarity). This is a lightweight teaching example, **not** embedding-based semantic chunking and not a production semantic chunker.

For each strategy, the chunking notebook reports chunk counts and size statistics, then previews up to three chunks. Sizes are measured in characters, not tokens. That notebook does not generate embeddings, perform retrieval, or connect to a vector database, so those statistics do not measure retrieval quality.

## Semantic and hybrid search demo

`vector_search_demo.ipynb` walks through retrieval step by step; `vector_search_demo.py` runs the same flow as a command-line demo. Both use the local `MACHINE LEARNING.pdf` as the Topic 10 source. The PDF has no literal "Topic 10" label; it is the course-notes source already present in this folder. The demo uses the same recursive splitter settings as the chunking notebook: 500 characters with 50 characters of overlap. The PDF is excluded from source control; after cloning, put a copy you are permitted to use in this folder.

The demo:

- Embeds the chunks locally with `sentence-transformers/all-MiniLM-L6-v2`; the model is downloaded on first run, while PDF text stays on the machine.
- Indexes the chunks in Chroma with a persisted local collection, and in an in-memory FAISS index.
- Runs five queries against both stores and prints the top three chunks with distance, source, page, and a text preview. Lower distance means closer; scores from the two stores use different metrics and should not be compared numerically.
- Compares FAISS similarity with MMR for one query.
- Demonstrates keyword + semantic hybrid retrieval using BM25 and FAISS via LangChain's `EnsembleRetriever`. This is a local rank-fusion concept demo; it does not connect to Elasticsearch.

The reading takeaway is that embeddings place document chunks and user queries in a shared vector space; a vector store indexes and searches those vectors, while a retriever provides a consistent query interface. Similarity prioritizes closeness to the query; MMR trades some closeness for result diversity. Hybrid retrieval combines BM25's exact-term matching with vector semantic matching and fuses their rankings, which helps when a query contains both a concept and an exact term such as `K-Prototypes`.

The Elastic article explains the hybrid-search motivation: lexical matching can miss paraphrases, while semantic matching can overlook exact identifiers; combining both helps with queries that need meaning and precise terms. This demo illustrates that idea locally with BM25 and vector retrieval rather than setting up Elasticsearch.

Reading:

- [LangChain semantic search: embeddings, vector stores, retrievers](https://docs.langchain.com/oss/python/langchain/knowledge-base)
- [LangChain vector store integrations](https://docs.langchain.com/oss/python/integrations/vectorstores)
- [LangChain Chroma integration](https://docs.langchain.com/oss/python/integrations/vectorstores/chroma)
- [Elastic: what hybrid search is and why it matters](https://www.elastic.co/search-labs/blog/langchain-elasticsearch-hybrid-search)

Install the requirements from the project root if needed:

```powershell
python -m pip install -r requirements.txt
```

Open `vector_search_demo.ipynb` in VS Code or Jupyter, select the project Python environment, and run its cells from top to bottom. Alternatively, from the project root, run the script:

```powershell
python ".\Embeddings & Vector Databases\vector_search_demo.py"
```

Chroma persists its index in `.vector_search_data\chroma` beside the script. FAISS is rebuilt in memory each run.

## Dependency note

PDF loading uses `PyPDFLoader` from `langchain-community`. The package currently emits a sunset/deprecation warning; consider a maintained PDF-loader integration before adopting this loader in a production application.

## RAG continuation

The end of `vector_search_demo.ipynb` reuses the FAISS index to demonstrate both a fixed retrieve-then-generate RAG chain and an agentic RAG agent with a retrieval tool. Local embeddings and retrieval do not require a Hugging Face API key. The generation examples use Groq and require `GROQ_API_KEY` in the environment or project `.env`; retrieved excerpts are sent to Groq when those cells run. This index covers the local machine-learning PDF and does not provide live web research.
