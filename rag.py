import os
import sys
import numpy as np
from google import genai

# Read the Gemini API key from your environment variables.
api_key = os.environ.get("GEMINI_API_KEY")
if not api_key:
    raise RuntimeError("Please set GEMINI_API_KEY before running this script.")

client = genai.Client(api_key=api_key)

# Model used to convert text into number vectors (embeddings)
EMBEDDING_MODEL = "gemini-embedding-001"

# Model used to read the matched notes and write the final answer
CHAT_MODEL = "gemini-3.5-flash-lite"

def chunk_text(text: str, words_per_chunk: int = 120) -> list[str]:
    """Split long notes into smaller chunks of ~120 words."""
    words = text.split()
    chunks = []

    for start in range(0, len(words), words_per_chunk):
        piece = words[start : start + words_per_chunk]
        if piece:
            chunks.append(" ".join(piece))

    return chunks


def get_embedding(text: str) -> list[float]:
    """Turn text into a numeric embedding vector."""
    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=text,
    )
    return list(response.embeddings[0].values)


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute similarity between two vectors (higher = closer meaning)."""
    a = np.array(vec_a, dtype=np.float32)
    b = np.array(vec_b, dtype=np.float32)

    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return float(np.dot(a, b) / (norm_a * norm_b))


def find_best_chunks(
    question: str,
    chunks: list[str],
    chunk_vectors: list[list[float]],
    top_k: int = 2,
) -> list[str]:
    """Find the top_k most similar chunks for the user's question."""
    question_vector = get_embedding(question)
    scored_chunks = []

    for chunk, chunk_vec in zip(chunks, chunk_vectors):
        score = cosine_similarity(question_vector, chunk_vec)
        scored_chunks.append((score, chunk))

    scored_chunks.sort(key=lambda pair: pair[0], reverse=True)
    return [chunk for _, chunk in scored_chunks[:top_k]]


def answer_from_notes(question: str, notes_file: str = "notes.txt", top_k: int = 2) -> str:
    """Load notes, chunk & embed them, retrieve matching chunks, and generate an answer."""
    if not os.path.exists(notes_file):
        return f"Could not find '{notes_file}'."

    with open(notes_file, "r", encoding="utf-8") as f:
        raw_notes = f.read().strip()

    if not raw_notes:
        return f"'{notes_file}' is empty."

    chunks = chunk_text(raw_notes, words_per_chunk=120)
    chunk_vectors = [get_embedding(c) for c in chunks]
    relevant_chunks = find_best_chunks(question, chunks, chunk_vectors, top_k=top_k)
    context_text = "\n\n---\n\n".join(relevant_chunks)

    prompt = (
        "Answer the question using ONLY the notes below.\n"
        "If the notes do not contain the answer, say that it is not in the notes.\n\n"
        f"NOTES:\n{context_text}\n\n"
        f"QUESTION:\n{question}"
    )

    response = client.models.generate_content(
        model=CHAT_MODEL,
        contents=prompt,
    )
    return response.text or "No answer generated."


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print('Usage: python rag.py "Your question here"')
        sys.exit(1)

    user_question = " ".join(sys.argv[1:]).strip()
    print(answer_from_notes(user_question))
