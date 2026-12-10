# Notes Q&A (Simple Python RAG)

A minimal Retrieval-Augmented Generation (RAG) script in Python that answers questions over `notes.txt` using embeddings, cosine similarity, and Gemini.

## How It Works
1. Splits `notes.txt` into word chunks (`chunk_text`).
2. Converts each chunk into a vector (`get_embedding`).
3. Embeds the question and ranks chunks by `cosine_similarity` (`find_best_chunks`).
4. Passes the top matching chunks into a prompt for the LLM (`answer_from_notes`).

## Setup & Run
```bash
pip install -r requirements.txt
export GEMINI_API_KEY="your_api_key_here"
python rag.py "What does &x give in C?"