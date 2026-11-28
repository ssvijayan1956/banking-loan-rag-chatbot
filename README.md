# Apex National Bank — Loan Policy RAG Chatbot

A Streamlit-based Retrieval-Augmented Generation (RAG) chatbot for the **Banking (Loan)** domain.

## Architecture
- **UI**: Streamlit (`streamlit_app.py`) with chat, source grounding citations, full 3-page document viewer with search, and FAISS chunk inspector.
- **Knowledge Base**: Hardcoded 3-page Banking & Loan Policy (`loan_document.py`).
- **Embeddings**: OpenAI `text-embedding-3-small`
- **Vector Database**: In-memory `FAISS` index cached via `@st.cache_resource`
- **LLM**: DeepSeek `deepseek-chat` (`temperature=0.0` for strict grounding)

## Run Locally

```bash
pip install -r requirements.txt
```

Set `OPENAI_API_KEY` and `DEEPSEEK_API_KEY` in `.env` or `.streamlit/secrets.toml` (see `.streamlit/secrets.toml.example`), then run:

```bash
streamlit run streamlit_app.py
```

## Deploy to Streamlit Community Cloud

1. Push this directory to a GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io/) and click **New app**.
3. Select your repository, branch, and set **Main file path** to `streamlit_app.py`.
4. Open **Advanced settings -> Secrets** and add:
   ```toml
   OPENAI_API_KEY = "sk-..."
   DEEPSEEK_API_KEY = "sk-..."
   ```
5. Click **Deploy**.
