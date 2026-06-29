import os 
import chromadb
from chromadb.utils import embedding_functions
from openai import OpenAI
from dotenv import load_dotenv
import re
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from groq import Groq



DATA_PATH = "data"
CHUNK_SIZE = 500  
CHUNK_OVERLAP = 100

load_dotenv()

groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))



# load
def load_doc(file_path: str) -> str:
    """
    Read a text/markdown file 
    """
    with open(file_path, "r", encoding='utf-8') as f:
        return f.read()
    
# chunk    
def chunk_txt(text:str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[dict]:
    """
    split it into overlapping chunks.
    Returns a list of dicts with 'id', 'text', and 'source'. 
    """
    chunks = []
    start = 0
    idx = 0

    while start < len(text):
        end = start + chunk_size
        chunk_text = text[start:end].strip()

        if chunk_text:
            chunks.append({
                "id":  f"chunk_{idx}",
                "text": chunk_text,
                "source": os.path.basename(DATA_PATH),
            })
            idx += 1

        start += chunk_size - overlap

    print(f"[load] {len(chunks)} chunks from '{DATA_PATH}'")
    return chunks

# store 
def build_vectorstore(chunks: list[dict], collection_name: str = "documents") -> chromadb.Collection:
    """
    Embed each chunk with OpenAI and store in a local ChromaDB collection.
    Re-uses an existing collection if it already contains documents.
    """
    embedding_fn = SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"   # downloads ~80MB on first run
)

    db = chromadb.PersistentClient(path="./chroma_db")
    collection = db.get_or_create_collection(
        name=collection_name,
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"}
    )

    if collection.count() == 0:
        collection.add(
            ids=[c["id"]   for c in chunks],
            documents=[c["text"] for c in chunks],
            metadatas=[{"source": c["source"]} for c in chunks],
        )
        print(f"[store] Added {len(chunks)} chunks to '{collection_name}'")
    else:
        print(f"[store] Collection '{collection_name}' already has {collection.count()} chunks — skipping insert")
    return collection

# retrive 
def retrieve(query:str, collection: chromadb.Collection, top_k: int = 3) -> list[str]:
    """
    Embed the query and return the top-k most similar chunks.
    """
    result = collection.query(
        query_texts=[query],
        n_results=top_k,
    )
    docs = result["documents"][0]
    print(f"[retrieve] Found {len(docs)} relevant chunks")
    return docs

# generate 
def generate(query: str, context_chunks: list[str]) -> str:
    """
    Feed retrieved chunks as context to the LLM and get an answer.
    """
    context = "\n\n---\n\n".join(context_chunks)
    system_prompt = (
        "You are a helpful assistant. Answer the user's question using ONLY "
        "the context provided below. If the answer isn't in the context, say "
        "'I don't know based on the provided document.'\n\n"
        f"CONTEXT:\n{context}"
    )

    response = groq_client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "system",  "content": system_prompt},
            {"role": "user",    "content": query},
        ],
        temperature=0,
    )

    print(response)
    return response.choices[0].message.content

# rag pipeline 
def rag_query(query: str, collection: chromadb.Collection) -> str:
    """End-to-end: retrieve relevant chunks, then generate an answer."""

    chunks = retrieve(query, collection)
    ans = generate(query, chunks)

    return ans


# main 
if __name__ == "__main__":


    print("📖 Loading document...")
    file_path = os.path.join(DATA_PATH, "Metamorphosis.md")
    raw_text = load_doc(file_path)
    print(f"   Loaded {len(raw_text)} characters")

    print("✂️  Chunking text...")
    chunks = chunk_txt(raw_text)
    print(f"   Created {len(chunks)} chunks")

    collection = build_vectorstore(chunks)

    print("\n=== RAG ready! Type your question (or 'quit' to exit) ===\n")
    while True:
        query = input("You: ").strip()
        if query.lower() in ("quit", "exit", "q"):
            break
        if not query:
            continue
 
        answer = rag_query(query, collection)
        print(f"\nAssistant: {answer}\n")



# queries = [
#         "What happens to Gregor Samsa when he wakes up?",
#         "How does Gregor's family react to his transformation?",
#         "What job did Gregor do before his transformation?",
#         "What does Gregor eat after becoming an insect?"
#     ]