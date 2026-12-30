# Customer Care RAG Chatbot

A chatbot that answers support questions for AmazonHelp, SpotifyCares and Tesco, using past company replies on Twitter.

**Data:** Kaggle "Customer Support on Twitter", cleaned into customer-reply pairs (`cust.support.csv`).

**Stack:** LangChain, ChromaDB, `BAAI/bge-small-en-v1.5` embeddings, Groq (`openai/gpt-oss-120b`), Streamlit.

## Architecture

```mermaid
flowchart LR
    A[Support tweets] --> B[Clean and pair] --> C[Embed] --> D[(ChromaDB)]
    Q[User question] --> R[Retrieve top 4] --> P[Prompt with context] --> L[Groq LLM] --> U[Streamlit chat]
    D --> R
```

Each customer-reply pair is short, so it is indexed as one chunk.

## Run locally

1. `pip install -r requirements.txt`
2. Create a `.env` file containing `GROQ_API_KEY=your_key`
3. `python -m streamlit run app.py`

The first question builds the index if `chroma_db_v2` is missing, which takes a while.

## Evaluation (RAGAS)

| Metric | Score |
|---|---|
| Faithfulness | to be added |
| Answer relevancy | to be added |

## Limitations

- Many past replies only ask for more details.
- Links were removed from replies.
- The bot cannot check orders or accounts.
