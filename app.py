import os
import re
import streamlit as st
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableParallel
from langchain_core.output_parsers import StrOutputParser

# .env file-la irundhu GOOGLE_API_KEY load pannum
load_dotenv()

if not os.getenv("GOOGLE_API_KEY"):
    st.error("⚠️ GOOGLE_API_KEY not found! `.env` file-la API key add pannunga.")
    st.stop()

st.set_page_config(page_title="RBG.AI Assistant", page_icon="🤖")
st.title("🤖 RBG.AI Website Chatbot")

@st.cache_resource
def load_rag_chain():
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    vector_db = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)

    stored_data = vector_db.get()
    all_docs = [
        Document(page_content=text, metadata=meta or {})
        for text, meta in zip(stored_data["documents"], stored_data["metadatas"])
    ]

    if not all_docs:
        st.error("⚠️ Vector DB empty-a iruku! Mothalla terminal-la `python ingest.py` run pannunga.")
        st.stop()

    vector_retriever = vector_db.as_retriever(search_kwargs={"k": 6})
    bm25_retriever = BM25Retriever.from_documents(all_docs)
    bm25_retriever.k = 6

    stop_words = {"who", "is", "what", "are", "the", "a", "an", "in", "of", "for", "to", "about", "rbg", "ai", "tell", "me"}

    def hybrid_retrieve(query):
        # 1. Direct case-insensitive keyword match (exact names/terms-ku 100% accuracy)
        keywords = [w.lower() for w in re.findall(r"\w+", query) if len(w) > 2 and w.lower() not in stop_words]
        exact_docs = []
        if keywords:
            scored = []
            for doc in all_docs:
                content_lower = doc.page_content.lower()
                score = sum(1 for kw in keywords if kw in content_lower)
                if score > 0:
                    scored.append((score, doc))
            scored.sort(key=lambda x: x[0], reverse=True)
            exact_docs = [doc for _, doc in scored[:6]]

        # 2. BM25 + Vector search
        vec_docs = vector_retriever.invoke(query)
        kw_docs = bm25_retriever.invoke(query)

        seen = set()
        merged = []
        for doc in exact_docs + kw_docs + vec_docs:
            if doc.page_content not in seen:
                seen.add(doc.page_content)
                merged.append(doc)
        return merged[:12]

    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", temperature=0.0)

    system_prompt = (
        "You are an official, highly accurate assistant for RBG.AI. "
        "Answer the user's question strictly using ONLY the provided context from the RBG.AI website. "
        "Pay close attention to names, roles, designations, products, and specific details. "
        "Do NOT guess or make up information. If the exact answer is not present in the context, "
        "state clearly: 'I could not find that specific information on the RBG.AI website.'\n\n"
        "Context:\n{context}"
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])

    def format_docs(docs):
        return "\n\n---\n\n".join(doc.page_content for doc in docs)

    answer_chain = (
        {"context": lambda x: format_docs(x["docs"]), "input": lambda x: x["input"]}
        | prompt
        | llm
        | StrOutputParser()
    )

    return RunnableParallel(
        {"docs": hybrid_retrieve, "input": RunnablePassthrough()}
    ).assign(answer=answer_chain)

rag_chain = load_rag_chain()

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if user_query := st.chat_input("RBG.AI pathi enna therinjukanum?"):
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):
        with st.spinner("Searching RBG.AI database..."):
            result = rag_chain.invoke(user_query)
            answer = result["answer"]

            sources = list(dict.fromkeys(
                doc.metadata.get("source") for doc in result["docs"] if doc.metadata.get("source")
            ))

            full_response = answer
            if sources:
                source_links = "\n".join(f"- {url}" for url in sources)
                full_response += f"\n\n**Sources:**\n{source_links}"

            st.markdown(full_response)

    st.session_state.messages.append({"role": "assistant", "content": full_response})