import os
import numpy
import json
from openai import OpenAI 
from dotenv import load_dotenv 

load_dotenv()

client = OpenAI(
    base_url = os.getenv("BASE_URL"),
    api_key = os.getenv("API_KEY")
)

EMBED_MODEL = os.getenv("MODEL")
KB_FOLDER = os.getenv("KB_FOLDER")
VECTOR_STORE_FILE = os.getenv("VECTOR_STORE_FILE")

def get_embedding(text):
    response = client.embeddings.create(
        model = EMBED_MODEL,
        input = text
    )
    return response.data[0].embedding

def cosine_similarity(A,B):
    dot_prod = numpy.dot(A,B)
    norm_a = numpy.linalg.norm(A)
    norm_b = numpy.linalg.norm(B)
    return dot_prod / (norm_a * norm_b)

def load_documents(folder=KB_FOLDER):
    documents = []
    for filename in sorted(os.listdir(folder)):
        if not filename.endswith(".txt"):
            continue
        path = os.path.join(folder,filename)
        with open(path, "r", encoding = "utf-8") as f:
            documents.append(
                {
                    "source" : filename,
                    "text" : f.read()
                }
            )
    return documents 

def add_embeddings(chunks):
    for chunk in chunks:
        emb = get_embedding(chunk["text"])
        chunk["vector"] = emb
    return chunks

def search(user_query,chunks,top_k=3):
    query_vector = get_embedding(user_query)
    results = []
    for chunk in chunks:
        score = cosine_similarity(query_vector,chunk["vector"])
        results.append(
            {
                "score" : score,
                "chunk_id" : chunk["chunk_id"],
                "source" : chunk["source"],
                "text" : chunk["text"],
                "size" : len(chunk["text"])
            }
        )
    results.sort(key = lambda x : x["score"], reverse = True)
    return results[:top_k]

def create_chunks():
    chunks = []
    documents = load_documents()
    for doc in documents:
        chunks.extend(chunk_document(doc))
    return chunks

def chunk_document(doc):
    chunks = []
    chunk_id = 0
    for part in doc["text"].split("\n\n"):
        part = part.strip()
        if part:
            chunks.append(
                {
                    "source" : doc["source"],
                    "chunk_id" : chunk_id,
                    "text" : part
                }
            )
            chunk_id += 1
    return chunks

def test(user_query,chunks,top_k=3):
    print(f"\n User Query: {user_query}")
    results = search(user_query,chunks,top_k=3)
    for r in results:
        print(f"{r['score']} matching score with {r['source']} of length {r['size']}")
        print(f"{r['text']}\n")

def save_vector_store(chunks):
    with open(VECTOR_STORE_FILE, "w", encoding = "utf-8") as f:
        json.dump(chunks, f, indent = 4)

def load_vector_store():
    with open(VECTOR_STORE_FILE, "r", encoding = "utf-8") as f:
        return json.load(f)

# chunks = create_chunks()
# chunks = add_embeddings(chunks)

chunks = []
if os.path.exists(VECTOR_STORE_FILE):
    chunks = load_vector_store()
    print(f"Loaded {len(chunks)} chunks from the vector store file {VECTOR_STORE_FILE}")
else:
    chunks = create_chunks()
    chunks = add_embeddings(chunks)
    save_vector_store(chunks)
    print(f"Created and embedded {len(chunks)} chunks and saved to the vector store file {VECTOR_STORE_FILE}")

user_query = "When the payment service was down for 47 minutes"
test(user_query,chunks,3)
