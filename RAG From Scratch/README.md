# Airi RAG — Your Personal Document Intelligence Assistant

Airi is a local, terminal-based Retrieval-Augmented Generation (RAG) application that allows users to ask questions about documents and receive context-aware answers. It combines semantic search using vector embeddings with a locally hosted LLM through Ollama.

## ✨ Overview

Airi retrieves relevant information from your documents and uses it as context to generate answers.

The application follows a simple RAG pipeline:

1. **Document Loading:** Reads the source document.
2. **Chunking:** Splits the source document into smaller, overlapping text chunks using LangChain's `RecursiveCharacterTextSplitter`.
3. **Embedding Generation:** Converts text chunks into vector embeddings using Nomic Embed Text.
4. **Retrieval:** Generates an embedding for the user's query and retrieves the top-k most relevant chunks using cosine similarity.
5. **Response Generation:** Passes the retrieved context and user's question to Qwen 3 to generate a response.

## 💡 Motivation

I built Airi to understand how Retrieval-Augmented Generation works beyond simply using existing frameworks and abstractions.

I wanted to explore how documents are transformed into vector representations, how semantic similarity enables information retrieval, and how retrieved information can be incorporated into an LLM's context to generate more relevant responses.

The goal was to understand the fundamental components of a RAG system by implementing the retrieval pipeline myself.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Application development |
| Ollama | Local model inference |
| Nomic Embed Text | Text embedding generation |
| Qwen 3 (4B Instruct) | Response generation |
| NumPy | Vector operations and cosine similarity |
| LangChain Text Splitters | Document chunking |

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com/download) installed and running.
- [UV](https://docs.astral.sh/uv/) (recommended) or pip.

### 1. Clone the repository

```bash
git clone <repository-url>
cd <repository-name>
```

### 2. Install dependencies

**Using UV (recommended):**

```bash
uv init
uv add ollama numpy langchain-text-splitters
```

**Using pip:**

```bash
pip install ollama numpy langchain-text-splitters
```

### 3. Download the required models

```bash
ollama pull nomic-embed-text
ollama pull qwen3:4b-instruct
```

### 4. Add your document

Place your Markdown document inside the `docs/` directory.

Update the document path in `rag.py` if necessary:

```python
path_to_doc = "docs/handbook.md"
```

### 5. Run the application

**Using UV:**

```bash
uv run rag.py
```

**Using pip:**

```bash
python rag.py
```

## 📖 Usage

Once the application starts, enter your question in the terminal:

```text
Ask Airi: What is the purpose of this handbook?
```

Airi retrieves the three most relevant document chunks and uses them to generate an answer.

You can continue asking questions interactively.

To exit, use `Ctrl + C`.

### Configuration

The following parameters can be modified in `rag.py`:

| Parameter | Default | Description |
|---|---|---|
| `EMBED_MODEL` | `nomic-embed-text:latest` | Embedding model identifier |
| `CHAT_MODEL` | `qwen3:4b-instruct` | LLM used for response generation |
| `chunk_size` | `1000` | Maximum chunk size |
| `chunk_overlap` | `100` | Overlap between consecutive chunks |
| `k` | `3` | Number of chunks retrieved |

### Retrieval Method

Airi uses cosine similarity to measure the similarity between the query embedding and document chunk embeddings.

Given two vectors \(A\) and \(B\), cosine similarity is calculated as:

Given two vectors \(A\) and \(B\), cosine similarity is calculated as:

$$
\operatorname{similarity}(A,B)
=
\frac{A \cdot B}{\|A\| \times \|B\|}
$$

The similarity score ranges from -1 to 1. Higher scores indicate greater directional similarity between the vectors.

The chunks with the highest similarity scores are selected as context for response generation.

## 📁 Project Structure

```text
.
├── docs/
│   ├── handbook.md
│   └── waifu.md
├── rag.py
├── README.md
└── ...
```

## 🤝 Contributing

Contributions, suggestions, and improvements are welcome.

1. Fork the repository.
2. Create a feature branch.
3. Make your changes.
4. Submit a pull request.

## 📚 Resources

- [Ollama – Nomic Embed Text](https://ollama.com/library/nomic-embed-text)
- [Ollama – Qwen 3](https://ollama.com/library/qwen3)
- [LangChain – Text Splitters](https://python.langchain.com/docs/concepts/text_splitters/)
- [How to Build RAG From Scratch in 50 Lines of Python](https://youtu.be/f9uAG3AQGWM?si=QDAM34xbpOY_JKOC)

---

*Built to explore and understand Retrieval-Augmented Generation from the ground up.*
