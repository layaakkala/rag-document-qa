# Document Q&A Assistant (LLM + RAG)

A retrieval-augmented generation (RAG) app that answers questions about your documents and cites its sources.
The model only sees the passages retrieved for each question, so answers stay grounded in the documents
and the app says "not found" when the answer is missing.

## How it works
```
documents -> chunk (400 chars, 80 overlap) -> embed -> vector store
question  -> embed -> top-k similar chunks -> prompt + context -> LLM -> answer with sources
```

| Step | File | Notes |
| --- | --- | --- |
| Load and chunk | `src/rag.py` | .md, .txt and .pdf; sentence-aware chunks with overlap |
| Embed | `src/rag.py` | `all-MiniLM-L6-v2` (sentence-transformers); TF-IDF fallback if it is not installed |
| Retrieve | `src/rag.py` | cosine similarity over an in-memory matrix |
| Answer | `src/rag.py` | `extractive` (no API key), `openai`, or `anthropic` |
| Evaluate | `src/evaluate.py` | hit@k and answer accuracy on `eval_questions.json` |
| UI | `app.py` | Streamlit, shows the answer and the retrieved passages |

## Run it
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py                                  # interface
python src/evaluate.py                                # evaluation
```

To use an LLM, copy your key into the environment and pick the mode in the app sidebar:
```bash
export OPENAI_API_KEY=...        # or ANTHROPIC_API_KEY=...
export LLM_PROVIDER=openai       # or anthropic (used by evaluate.py)
```
Without a key the app runs in `extractive` mode and shows the best matching passage.
Never commit API keys; `.env` is git-ignored.

## Use your own documents
Replace the sample files in `docs/` (three short fictional company policies) with your own PDFs or text files and
edit `eval_questions.json` to match.

## Evaluation
10 questions with a known source file and a fact that must appear in the answer.

| Setup | hit@3 | Answer accuracy |
| --- | --- | --- |
| TF-IDF embeddings, extractive answers | 90% | 90% |
| Sentence-transformer embeddings | [run and fill in] | [run and fill in] |
| LLM answers (OpenAI or Anthropic) | [run and fill in] | [run and fill in] |

The one miss with TF-IDF is "How long must a password be?": the policy says "at least 12 characters" and shares
few words with the question. Semantic embeddings should handle this better. Test it and record what you see.

## Limitations and next steps
- The vector store is in memory; switch to ChromaDB or FAISS for larger collections.
- Evaluation set is small; add more questions and harder cases.
- Ideas: reranking, hybrid keyword + vector search, conversation history, streaming answers.
