# Blog Generation with LangGraph

A Jupyter notebook that generates a blog draft through a LangGraph workflow:

1. The supervisor coordinates the workflow.
2. The researcher produces notes from the language model's existing knowledge.
3. The analyst turns those notes into an outline.
4. The writer creates a blog draft of approximately 500 words.
5. The supervisor reviews the intermediate results and may request revisions.

The researcher does not perform live web searches.

## Requirements

- Python 3.10 or later
- A Groq API key

## Setup on Windows

Open PowerShell in this project folder and create/activate a virtual environment:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the project dependencies:

```powershell
python -m pip install -r requirements.txt
```

Create a `.env` file in the project folder and add your Groq API key:

```text
GROQ_API_KEY=your_groq_api_key
```

Keep the API key private. Do not commit `.env` or paste the key into the notebook.

## Run the notebook

Open `blog_generation.ipynb` in VS Code with the Jupyter extension, select the environment you set up, and run the cells from top to bottom. The invocation cell runs the graph; inspect `response["draft"]` for the generated blog.

The workflow makes multiple sequential model requests. Runs can take time, and Groq may return HTTP 429 if the organization reaches its request or token limits. Check the Groq console limits and wait for the indicated reset before retrying.
