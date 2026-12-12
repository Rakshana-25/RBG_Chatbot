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

from ats_engine import evaluate_resume_ats, extract_text_from_pdf, load_jobs
from scheduler import schedule_and_notify_candidate, send_rejection_feedback_email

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

CAREER_TRIGGERS = (
    "apply", "job", "jobs", "career", "careers", "resume", "cv",
    "hiring", "vacancy", "vacancies", "opening", "openings", "offer",
    "offers", "position", "positions", "recruit", "recruitment", "internship",
)

st.set_page_config(
    page_title="RBG.AI Assistant",
    page_icon="🤖",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# Hide Streamlit sidebar completely for a single conversational interface
st.markdown(
    """
    <style>
        [data-testid="stSidebar"], [data-testid="collapsedControl"] {
            display: none !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

if "messages" not in st.session_state:
    st.session_state.messages = []
if "show_application_form" not in st.session_state:
    st.session_state.show_application_form = False

jobs_list = load_jobs()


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
        "You are the official AI assistant for RBG.AI. "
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
    """Extract matched team portraits or relevant page visuals from retrieved documents."""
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
    """Display retrieved portraits or visuals in a clean horizontal layout."""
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


def format_open_roles_message(jobs: list[dict]) -> str:
    """Format all available job openings into a clear conversational response."""
    lines = ["Here are the current career opportunities available at **RBG.AI**:\n"]
    for idx, job in enumerate(jobs, start=1):
        skills = ", ".join(job["required_skills"][:5])
        lines.append(
            f"{idx}. **{job['title']}** ({job['department']} | Experience: {job['experience']})\n"
            f"   - *Key Skills:* {skills}\n"
            f"   - *Overview:* {job['description']}"
        )
    lines.append(
        "\nPlease select your preferred role below, enter your **Full Name** and **Email Address**, "
        "and upload your **PDF resume** to submit your application."
    )
    return "\n".join(lines)


def render_inline_application_form() -> None:
    """Render an inline application card inside the chat stream without revealing internal ATS scores."""
    with st.chat_message("assistant"):
        with st.container(border=True):
            st.markdown("#### Submit Your Application")

            job_labels = [f"{j['title']} ({j['department']} — {j['experience']})" for j in jobs_list]
            selected_label = st.selectbox("Select Position *", job_labels, key="selected_job_role")
            selected_job = jobs_list[job_labels.index(selected_label)]

            with st.expander("View Role Requirements", expanded=False):
                st.markdown(f"**Required Skills:** {', '.join(selected_job['required_skills'])}")
                st.write(selected_job["description"])

            with st.form("inline_career_application_form", clear_on_submit=False):
                col1, col2 = st.columns(2)
                with col1:
                    candidate_name = st.text_input("Full Name *", placeholder="Enter your full name")
                with col2:
                    candidate_email = st.text_input("Email Address *", placeholder="Enter your email address")

                uploaded_pdf = st.file_uploader(
                    "Upload Resume (PDF only) *",
                    type=["pdf"],
                    help="Only PDF resumes are accepted.",
                )

                submitted = st.form_submit_button("Submit Application", type="primary", use_container_width=True)

            if submitted:
                clean_name = candidate_name.strip()
                clean_email = candidate_email.strip()
                email_valid = bool(re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", clean_email))

                if not clean_name:
                    st.error("Please enter your full name.")
                    return
                if not email_valid:
                    st.error("Please enter a valid email address.")
                    return
                if uploaded_pdf is None or not uploaded_pdf.name.lower().endswith(".pdf"):
                    st.error("Please upload your resume in PDF format.")
                    return

                with st.spinner("Reviewing your application..."):
                    resume_text = extract_text_from_pdf(uploaded_pdf.read())
                    if len(resume_text) < 80:
                        st.error("Unable to read text from the uploaded PDF. Please upload a text-based PDF resume.")
                        return

                    screening_result = evaluate_resume_ats(resume_text, selected_job)
                    is_shortlisted = screening_result["is_shortlisted"]

                if is_shortlisted:
                    with st.spinner("Finalizing your interview schedule..."):
                        try:
                            meeting_info = schedule_and_notify_candidate(
                                candidate_name=clean_name,
                                candidate_email=clean_email,
                                job_title=selected_job["title"],
                            )
                            outcome_message = (
                                f"Congratulations, **{clean_name}**! You have passed our initial screening "
                                f"for the **{selected_job['title']}** position at **RBG.AI**, and your technical "
                                f"interview has been scheduled.\n\n"
                                f"- **Scheduled Time:** {meeting_info['scheduled_time']}\n"
                                f"- **Google Meet Link:** {meeting_info['meet_link']}\n\n"
                                f"A calendar invitation and confirmation email have been sent to **{clean_email}**."
                            )
                        except Exception:
                            outcome_message = (
                                f"Congratulations, **{clean_name}**! You have passed our initial screening "
                                f"for the **{selected_job['title']}** position at **RBG.AI**. "
                                f"Our recruitment team will follow up shortly at **{clean_email}** with your "
                                f"Google Meet interview schedule."
                            )
                else:
                    try:
                        send_rejection_feedback_email(
                            candidate_name=clean_name,
                            candidate_email=clean_email,
                            job_title=selected_job["title"],
                        )
                    except Exception:
                        pass

                    outcome_message = (
                        f"Thank you for applying for the **{selected_job['title']}** position at **RBG.AI**, "
                        f"**{clean_name}**. After reviewing your profile during our initial screening, "
                        f"we regret to inform you that your application was not selected to proceed to the "
                        f"interview stage. An update has also been sent to **{clean_email}**."
                    )

                st.session_state.show_application_form = False
                st.session_state.messages.append({"role": "assistant", "content": outcome_message})
                st.rerun()


# -------------------- MAIN CONVERSATIONAL INTERFACE --------------------
header_col, action_col = st.columns([5, 1])
with header_col:
    st.title("RBG.AI Assistant")
    st.caption("Ask about RBG.AI products, research, leadership, or career opportunities.")
with action_col:
    st.write("")
    if st.session_state.messages and st.button("New Chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.show_application_form = False
        st.rerun()

rag_chain = load_rag_chain()

if not st.session_state.messages:
    with st.chat_message("assistant"):
        st.markdown(
            "Welcome to **RBG.AI**. How can I assist you today? You can ask about our AI solutions, "
            "research, leadership team, or current job openings."
        )

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("images"):
            render_images(message["images"])

if st.session_state.show_application_form:
    render_inline_application_form()

if user_query := st.chat_input("Ask about RBG.AI or inquire about open job roles..."):
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)

    if any(word in user_query.lower() for word in CAREER_TRIGGERS):
        roles_reply = format_open_roles_message(jobs_list)
        st.session_state.show_application_form = True
        st.session_state.messages.append({"role": "assistant", "content": roles_reply})
        st.rerun()

    with st.chat_message("assistant"):
        with st.spinner("Searching RBG.AI knowledge base..."):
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