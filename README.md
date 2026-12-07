🤖 RBG.AI Website Chatbot

An AI-powered Retrieval-Augmented Generation (RAG) chatbot built with "Streamlit", "LangChain", "ChromaDB", "Playwright", and "Google Gemini" that scrapes and answers questions accurately from `rbg.ai` website content.

✨ Features
- Deep SPA Web Scraping: Uses Playwright & BeautifulSoup to crawl hash-routed sub-pages, expand tabs/accordions, and extract modal/card content.
- Hybrid Retrieval: Combines exact keyword matching, BM25, and ChromaDB semantic vector search for high-precision answers.
- Rate-Limit Safe Ingestion: Processes vector embeddings in timed batches to respect API rate limits.
- Source Citations: Displays direct website source URLs alongside every generated answer.

🛠️ Tech Stack
- Frontend: Streamlit
- LLM & Embeddings: Google Gemini (`gemini-3.5-flash-lite` & `models/gemini-embedding-001`)
- Orchestration: LangChain
- Vector Store: ChromaDB + BM25Retriever
- Web Scraper: Playwright & BeautifulSoup4

🚀 Setup & Installation

1. Clone the repository:
   ```bash
   git clone [https://github.com/](https://github.com/)<your-username>/<your-repo-name>.git
   cd RBG_chatbot