# AI Engineer Journey: RAG Agent API

A production-ready AI Agent backend built with FastAPI, OpenRouter, and ChromaDB. This API features a ReAct (Reason + Act) agent loop with tool calling, RAG (Retrieval-Augmented Generation) evaluation, and LLMOps logging.

## 🔴 Live Demo
**Swagger UI API Docs:** [https://ai-engineer-journey-ss36.onrender.com/docs](https://ai-engineer-journey-ss36.onrender.com/docs)
*(Note: Hosted on Render free tier. May take 30-50s to cold start).*

## 🔴 Live Demos
1. **Chat with PDF (Full-Stack App):** [https://your-actual-app-name.streamlit.app](https://your-actual-app-name.streamlit.app)
2. **AI Agent API (Swagger Docs):** [https://ai-engineer-journey-ss36.onrender.com/docs](https://ai-engineer-journey-ss36.onrender.com/docs)

## 🚀 Features
- **AI Agent with Tool Calling:** Autonomously decides when to use a calculator or weather API to answer multi-step queries.
- **RAG Pipeline:** Uses HuggingFace embeddings and ChromaDB to answer questions based on local documents.
- **Guardrails:** Prevents infinite agent loops (max 5 iterations) and handles API errors gracefully.
- **Evaluation:** Includes an LLM-as-a-Judge script to score RAG faithfulness (Achieved 100% on test set).
- **LLMOps:** Custom logging to track latency, token usage, and estimated API costs.
- **Deployment:** Deployed to Render.

## 🛠️ Tech Stack
- **Backend:** Python 3.12, FastAPI, Uvicorn
- **AI/LLM:** OpenAI SDK (OpenRouter), LangChain, ChromaDB, HuggingFace
- **DevOps:** Docker, Render, Git

## 💻 How to Run Locally
1. Clone the repo:
   ```bash
   git clone https://github.com/sadiifti/ai-engineer-journey.git
   cd ai-engineer-journey