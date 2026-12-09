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

For each strategy, the notebook reports chunk counts and size statistics, then previews up to three chunks. Sizes are measured in characters, not tokens. The notebook does not generate embeddings, perform retrieval, or connect to a vector database, so these statistics do not measure retrieval quality.

## Dependency note

PDF loading uses `PyPDFLoader` from `langchain-community`. The package currently emits a sunset/deprecation warning; consider a maintained PDF-loader integration before adopting this loader in a production application.
