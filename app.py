import json
import os
import re

import streamlit as st
from dotenv import load_dotenv
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableParallel, RunnablePassthrough
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

if not os.getenv("GOOGLE_API_KEY"):
    st.error("GOOGLE_API_KEY not found. Please configure it in your .env file.")
    st.stop()

PERSIST_DIR = "./chroma_db"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LLM_MODEL = "gemini-3.5-flash-lite"

STOP_WORDS = {
    "who", "is", "what", "are", "the", "a", "an", "in", "of", "for",
    "to", "about", "rbg", "ai", "tell", "me", "show", "image", "photo",
    "picture", "qualification", "qualifications", "role", "bio",
}

st.set_page_config(page_title="RBG.AI Assistant", page_icon="🤖", layout="wide")
st.title("🤖 RBG.AI Multimodal Assistant")
st.caption("Ask about RBG.AI team members, qualifications, leadership, and products.")

with st.sidebar:
    st.header("Controls")
    if st.button("Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


@st.cache_resource
def load_rag_chain():
    """Initialize ChromaDB, BM25, and the hybrid retrieval-augmented generation chain."""
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    vector_db = Chroma(persist_directory=PERSIST_DIR, embedding_function=embeddings)

    stored_data = vector_db.get()
    all_docs = [
        Document(page_content=text, metadata=meta or {})
        for text, meta in zip(stored_data["documents"], stored_data["metadatas"])
    ]

    if not all_docs:
        st.error("Vector database is empty. Run `python ingest.py` before starting the app.")
        st.stop()

    vector_retriever = vector_db.as_retriever(search_kwargs={"k": 6})
    bm25_retriever = BM25Retriever.from_documents(all_docs)
    bm25_retriever.k = 6

    def hybrid_retrieve(query: str) -> list[Document]:
        """Prioritize exact/prefix person profile matches alongside BM25 and vector retrieval."""
        keywords = [
            word.lower()
            for word in re.findall(r"\w+", query)
            if len(word) > 2 and word.lower() not in STOP_WORDS
        ]

        exact_docs: list[Document] = []
        if keywords:
            scored_docs = []
            for doc in all_docs:
                content_lower = doc.page_content.lower()
                person_name = doc.metadata.get("person_name", "").lower()
                score = 0.0
                for kw in keywords:
                    if kw in content_lower:
                        score += 2.0
                    # Prefix match handles slight spelling variations (e.g., paramesh / parameshwaran)
                    if person_name and any(
                        part.startswith(kw[:6]) or kw.startswith(part[:6])
                        for part in person_name.split()
                        if len(part) >= 4
                    ):
                        score += 5.0
                if score > 0:
                    scored_docs.append((score, doc))
            scored_docs.sort(key=lambda item: item[0], reverse=True)
            exact_docs = [doc for _, doc in scored_docs[:6]]

        vec_docs = vector_retriever.invoke(query)
        kw_docs = bm25_retriever.invoke(query)

        seen_content: set[str] = set()
        merged_docs: list[Document] = []
        for doc in exact_docs + kw_docs + vec_docs:
            if doc.page_content not in seen_content:
                seen_content.add(doc.page_content)
                merged_docs.append(doc)

        return merged_docs[:12]

    llm = ChatGoogleGenerativeAI(model=LLM_MODEL, temperature=0.0)

    system_prompt = (
        "You are an official, accurate assistant for RBG.AI. "
        "Answer the user's question strictly using ONLY the provided context from the RBG.AI website. "
        "When asked about a team member or person, clearly state their full Name, Role/Designation, "
        "and Qualification/Bio details from the context. "
        "Do not guess or fabricate information. If the exact answer is not present in the context, "
        "respond with: 'I could not find that specific information on the RBG.AI website.'\n\n"
        "Context:\n{context}"
    )

    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", system_prompt),
            ("human", "{input}"),
        ]
    )

    def format_docs(docs: list[Document]) -> str:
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


def extract_relevant_images(
    query: str, docs: list[Document], max_images: int = 4
) -> list[dict[str, str]]:
    """Extract matched team portraits or relevant page visuals."""
    keywords = [
        word.lower()
        for word in re.findall(r"\w+", query)
        if len(word) > 2 and word.lower() not in STOP_WORDS
    ]

    candidates: list[tuple[float, str, str]] = []
    seen_urls: set[str] = set()

    for rank_idx, doc in enumerate(docs):
        raw_images = doc.metadata.get("images")
        if not raw_images:
            continue
        try:
            image_list = json.loads(raw_images)
        except json.JSONDecodeError:
            continue

        is_profile_doc = bool(doc.metadata.get("person_name"))

        for img in image_list:
            url = img.get("url", "")
            caption = img.get("caption", "")
            if not url or url in seen_urls:
                continue
            seen_urls.add(url)

            searchable_text = f"{caption} {url}".lower()
            keyword_hits = sum(
                1
                for kw in keywords
                if kw in searchable_text
                or any(
                    part.startswith(kw[:6]) or kw.startswith(part[:6])
                    for part in re.findall(r"\w+", searchable_text)
                    if len(part) >= 4
                )
            )

            if keyword_hits == 0:
                continue

            profile_boost = 10.0 if is_profile_doc else 0.0
            total_score = profile_boost + (keyword_hits * 3.0) - (rank_idx * 0.1)
            candidates.append((total_score, url, caption))

    candidates.sort(key=lambda item: item[0], reverse=True)
    return [{"url": url, "caption": cap} for _, url, cap in candidates[:max_images]]


def render_images(images: list[dict[str, str]]) -> None:
    """Display retrieved portraits or visuals in a clean gallery."""
    if not images:
        return
    columns = st.columns(min(len(images), 4))
    for idx, img in enumerate(images):
        with columns[idx]:
            try:
                caption = img["caption"][:100] if img["caption"] else None
                st.image(img["url"], caption=caption, width=220)
            except Exception:
                continue


rag_chain = load_rag_chain()

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("images"):
            render_images(message["images"])

if user_query := st.chat_input("Ask about any RBG.AI team member, role, or product..."):
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    with st.chat_message("assistant"):
        with st.spinner("Searching RBG.AI profiles & knowledge base..."):
            result = rag_chain.invoke(user_query)
            answer = result["answer"]

            sources = list(
                dict.fromkeys(
                    doc.metadata.get("source")
                    for doc in result["docs"]
                    if doc.metadata.get("source")
                )
            )

            not_found = "could not find that specific information" in answer.lower()
            matched_images = (
                [] if not_found else extract_relevant_images(user_query, result["docs"])
            )

            if matched_images:
                render_images(matched_images)

            full_response = answer
            if sources:
                source_links = "\n".join(f"- {url}" for url in sources)
                full_response += f"\n\n**Sources:**\n{source_links}"

            st.markdown(full_response)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": full_response,
            "images": matched_images,
        }
    )