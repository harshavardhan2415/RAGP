# RAG Research Paper Assistant

An AI-powered Research Paper Assistant that allows users to upload multiple research papers and ask questions using Retrieval-Augmented Generation (RAG). It retrieves relevant information from the uploaded documents and generates context-aware answers using locally hosted Large Language Models.

![RAG Research Paper Assistant](1.png)

## Overview

Reading and analyzing multiple research papers can be time-consuming. This project simplifies the process by providing an interactive application where users can upload research documents, explore their contents, compare findings, and obtain answers grounded in the source material.

The application combines semantic search, keyword-based retrieval, and Large Language Models to improve the relevance and accuracy of generated responses.

## Key Features

- **Multiple Document Upload:** Upload and process multiple research papers.
- **PDF Text Extraction:** Extract document content while retaining page-level metadata.
- **Semantic Chunking:** Divide documents into meaningful sections based on semantic similarity.
- **Recursive Text Splitting:** Split oversized sections into smaller chunks while maintaining overlap.
- **Embedding Generation:** Generate vector embeddings using Ollama's `nomic-embed-text` model.
- **Persistent Vector Storage:** Store document embeddings, text chunks, and metadata in ChromaDB.
- **Hybrid Search:** Combine dense vector retrieval with BM25 keyword-based retrieval.
- **Reciprocal Rank Fusion (RRF):** Merge retrieval results from multiple search methods.
- **LLM-Powered Responses:** Generate context-aware answers using Qwen 2.5 through Ollama.
- **Source References:** Retain document names and page numbers to identify retrieved information.
- **Local Execution:** Run the application using locally hosted models and storage.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| User Interface | Streamlit |
| PDF Processing | PyPDF |
| Embedding Model | Nomic Embed Text |
| LLM | Qwen 2.5 7B |
| Local Model Runtime | Ollama |
| Vector Database | ChromaDB |
| Keyword Retrieval | BM25 |
| Retrieval Optimization | Reciprocal Rank Fusion |
| Numerical Operations | NumPy |

## Architecture

The application follows a Retrieval-Augmented Generation pipeline:

1. **Document Ingestion:** Users upload multiple research papers through the Streamlit interface.
2. **Text Extraction:** Extract text from PDFs while preserving page information and document metadata.
3. **Text Preprocessing:** Clean unnecessary whitespace and formatting while retaining important scientific content.
4. **Semantic Chunking:** Group related sentences using embedding similarity to identify meaningful topic boundaries.
5. **Recursive Splitting:** Divide oversized chunks into smaller sections with configurable overlap.
6. **Embedding Generation:** Convert text chunks into numerical vector representations using Nomic Embed Text.
7. **Vector Storage:** Store embeddings, extracted text, and metadata in a persistent ChromaDB collection.
8. **Hybrid Retrieval:** Retrieve relevant passages using dense vector search and BM25 keyword search.
9. **Rank Fusion:** Apply Reciprocal Rank Fusion to combine the ranked retrieval results.
10. **Response Generation:** Pass the retrieved context and user query to Qwen 2.5 to generate an evidence-grounded response.

## Project Structure

```text
RAG_Research_Assistant/
│
├── app.py
├── requirements.txt
├── .gitignore
├── 1.png
│
└── chroma_db/
    └── Persistent vector database files
```

The `1.png` file is the application screenshot used in this README. Add your screenshot to the project root.

The `chroma_db/` directory is generated when the application creates its persistent vector database.

## Prerequisites

Install the following before running the application:

- Python 3.11 or later
- Ollama
- Qwen 2.5 7B model
- Nomic Embed Text model

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/your-username/RAG_Research_Assistant.git

cd RAG_Research_Assistant
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it:

**Windows**

```bash
venv\Scripts\activate
```

**Linux / macOS**

```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download Ollama models

Install Ollama and execute:

```bash
ollama pull qwen2.5:7b
ollama pull nomic-embed-text
```

Ensure the Ollama service is running before starting the application.

### 5. Run the application

```bash
streamlit run app.py
```

Open the local Streamlit URL displayed in your terminal.

## How to Use

1. Launch the application.
2. Upload your research paper PDFs.
3. Start document indexing.
4. Wait for text extraction, chunking, embedding generation, and vector storage to complete.
5. Enter a question related to the uploaded research papers.
6. The application retrieves relevant passages using hybrid search.
7. The LLM generates an answer based on the retrieved document context.

## Persistent Storage

ChromaDB uses local persistent storage to retain indexed document information.

The `chroma_db/` directory stores:

- Document embeddings
- Extracted text chunks
- Document filenames
- Page-level metadata
- Vector database index files

This allows previously indexed documents to remain available after restarting the application, provided the same database directory and collection are reused.

**Note:** The original PDF files are not automatically stored in ChromaDB. The database stores their extracted text chunks, embeddings, and metadata.

## Future Improvements

- Cross-encoder reranking for improved retrieval relevance.
- Maximum Marginal Relevance (MMR) for reducing redundant results.
- OCR support for scanned research papers.
- Incremental document indexing.
- Advanced document comparison and citation verification.
- RAG evaluation using metrics such as faithfulness, answer relevancy, and context precision.
- Support for additional document formats and larger research collections.

## Learning Outcomes

Through this project, I explored and implemented key concepts in Generative AI and Retrieval-Augmented Generation, including:

- Document ingestion and preprocessing.
- Semantic and recursive text chunking.
- Embedding generation and vector databases.
- Dense and sparse information retrieval.
- Hybrid search and Reciprocal Rank Fusion.
- Prompt engineering and context-grounded generation.
- Running LLMs locally using Ollama.

## License

This project is intended for educational and learning purposes. You are welcome to explore and adapt it.