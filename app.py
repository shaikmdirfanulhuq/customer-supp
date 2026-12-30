"""Customer care RAG chatbot. Run with: python -m streamlit run app.py"""
import os

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

COMPANIES = ["AmazonHelp", "SpotifyCares", "Tesco"]


@st.cache_resource
def load():
    """Load the index (building it on first run) and the LLM once."""
    load_dotenv(".env", override=True)  # local runs
    try:
        os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]  # Streamlit Cloud
    except (KeyError, FileNotFoundError):
        pass
    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-en-v1.5",
        encode_kwargs={"normalize_embeddings": True},
    )
    db = Chroma(persist_directory="chroma_db_v2", embedding_function=embeddings)
    if not db.get(limit=1)["ids"]:
        pairs = pd.read_csv("cust.support.csv").fillna("")
        pairs = pairs[~pairs.answer.str.strip().str.endswith(":")]
        docs = [
            Document(page_content=f"{r.context} {r.question}".strip(),
                     metadata={"company": r.company, "answer": r.answer})
            for r in pairs.itertuples()
        ]
        db.add_documents(docs, ids=[str(i) for i in range(len(docs))])
    return db, ChatGroq(model="openai/gpt-oss-120b", temperature=0)


def answer(query, company, history):
    db, llm = load()
    # Search with the last two customer messages too, so "laptop" keeps its meaning
    earlier = [text for role, text in history if role == "user"][-2:]
    search = " ".join(earlier + [query])
    found = db.similarity_search(search, k=4, filter={"company": company})
    chat = "\n".join(f"{role}: {text}" for role, text in history[-6:])
    context = "\n\n".join(
        f"Customer: {d.page_content}\nReply: {d.metadata['answer']}" for d in found
    )
    prompt = f"""You are a customer support assistant for {company}.
If the customer only greets or thanks you, reply politely and ask how you can help.
For problems, answer using only the past replies below. If they don't help, say you
don't have that information, or ask one question to understand the problem better.
Write in your own words. The links in the past replies were removed, so never say
"here" or refer to a link. If the steps themselves are not given, don't mention them.
Don't claim you have checked any order or account, and don't invent links or policies.

Past replies:
{context}

Conversation so far:
{chat}

Customer message: {query}"""
    return llm.invoke(prompt).content, found


st.title("Customer Care Chatbot")
company = st.sidebar.selectbox("Company", COMPANIES)

# Keep a separate chat history for each company
history = st.session_state.setdefault(company, [])
for role, text in history:
    st.chat_message(role).write(text)

if query := st.chat_input("Describe your problem"):
    st.chat_message("user").write(query)
    try:
        with st.spinner("Searching past replies..."):
            reply, sources = answer(query, company, history)
    except Exception as error:
        st.error(f"Could not get an answer ({type(error).__name__}). Check your key and request limit.")
    else:
        with st.chat_message("assistant"):
            st.write(reply)
            with st.expander("Retrieved past replies"):
                for d in sources:
                    st.text(f"Customer: {d.page_content}\nReply: {d.metadata['answer']}")
        history += [("user", query), ("assistant", reply)]
