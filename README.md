 RBG.AI MULTIMODEL ASSISSTANT

An AI-powered Retrieval-Augmented Generation (RAG) chatbot and automated recruitment assistant built with "Streamlit", "LangChain", "ChromaDB", "Playwright", and "Google Gemini". It answers questions accurately using scraped content and visuals from `rbg.ai`, and seamlessly handles job inquiries, PDF resume screening, and interview scheduling within a unified conversational interface.

---

✨ FEATURES

- Deep SPA Web Scraping & Asset Caching: Uses Playwright and BeautifulSoup4 to crawl React hash-routed pages, expand interactive tabs/accordions, extract team profile cards, and cache portraits locally.
- Hybrid Multimodal Retrieval: Combines exact/prefix keyword matching, BM25 lexical search, and ChromaDB semantic vector search (`all-MiniLM-L6-v2`) to deliver grounded answers with source citations and matched team/product images.
- Unified Conversational Interface: Single-stream chat experience with no sidebar clutter—asking about open roles displays available positions from `jobs.json` and triggers an inline application form.
- Confidential Hybrid ATS Screening: Evaluates uploaded PDF resumes (`pypdf`) against selected job descriptions using a weighted hybrid score (70% Gemini structured skill/role evaluation + 30% semantic embedding similarity) while keeping internal scoring metrics strictly confidential.
- Automated Email Notifications & Interview Scheduling: Shortlisted candidates automatically receive an HTML confirmation email via Gmail SMTP with their scheduled interview slot (next business day at 11:00 AM IST) and Google Meet link, while non-shortlisted applicants receive a polite status update.

---

🛠️ TECH STACK

- Frontend: Streamlit
- LLM: Google Gemini (`gemini-3.5-flash-lite`)
- Embeddings: Local HuggingFace (`sentence-transformers/all-MiniLM-L6-v2`)
- Orchestration: LangChain (`RunnableParallel`, `BM25Retriever`)
- Vector Database: ChromaDB
- Web Scraper & PDF Parser: Playwright, BeautifulSoup4, `pypdf`
- Notifications: Python `smtplib` (Gmail SMTP)

---

📁 PROJECT STRUCTURE

```text
RBG_chatbot/
├── app.py              # Main Streamlit conversational UI, RAG pipeline & inline ATS form
├── ingest.py           # Playwright web scraper, image cacher & ChromaDB vector ingestion
├── ats_engine.py       # PDF text extraction & hybrid ATS resume evaluation engine
├── scheduler.py        # Business-day slot calculator & Gmail SMTP HTML email sender
├── jobs.json           # Structured job descriptions & required skills for open roles
├── assets/             # Cached website & team profile images
├── requirements.txt    # Python dependencies
└── .env                # Environment variables (excluded from Git)