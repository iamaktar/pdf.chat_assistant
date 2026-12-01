# 📄 PDF Chat Assistant

A Retrieval-Augmented Generation (RAG) web application built with Python and Streamlit. Upload multiple PDFs, ask follow-up questions with conversational memory, and get streamed, grounded answers with exact filename and page citations.

## 🚀 Live Demo

🔗 **[Open PDF Chat Assistant on Streamlit Cloud](https://your-app-name.streamlit.app/)** *(replace with your live URL)*

## 📸 Screenshot

![PDF Chat Assistant UI](assets/screenshot_pca.png)

## ✨ Features

- **Multi-PDF Ingestion:** Upload and index multiple PDF documents simultaneously with automatic handling for encrypted or scanned image-only files.
- **Pure-Python Local Vector Search:** Fast cosine-similarity search powered by NumPy with local JSON persistence—no C++ build tools required.
- **Conversational Memory:** Automatically reformulates follow-up questions into standalone search queries before retrieval.
- **Grounded Answers & Citations:** Summarizes, classifies, and answers directly from your uploaded PDFs with inline `(Filename, Page X)` citations and an expandable **Sources** panel.
- **Real-Time Streaming:** Streams responses token-by-token in a clean Streamlit chat interface.
- **Resilient LLM Support:** Built-in automatic fallback handling for Gemini API demand spikes (`503`), plus modular support for OpenAI (`gpt-4o-mini`).

## 🛠️ Tech Stack

- **Frontend / UI:** Streamlit
- **LLMs & Embeddings:** Google GenAI SDK (`google-genai`) / OpenAI SDK (`openai`)
- **PDF Parsing:** `pypdf`
- **Vector Search:** `numpy` (Cosine Similarity)

## 📁 Project Structure

```text
pdf.chat_assistant/
├── assets/
│   └── screenshot_pca.png  # Application screenshot
├── app.py                  # Streamlit UI and session state
├── rag_pipeline.py         # PDF parsing, chunking, vector store, and RAG logic
├── config.py               # Environment configuration and validation
├── requirements.txt        # Python dependencies
├── .env.example            # Environment variable template
├── .gitignore              # Git ignore rules
└── README.md               # Project documentation