import os
import numpy
from openai import OpenAI 
from dotenv import load_dotenv 

load_dotenv()

client = OpenAI(
    base_url = os.getenv("BASE_URL"),
    api_key = os.getenv("API_KEY")
)

EMBED_MODEL = os.getenv("MODEL")
KB_FOLDER = os.getenv("KB_FOLDER")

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

def add_embeddings(documents):
    for doc in documents:
        emb = get_embedding(doc["text"])
        doc["vector"] = emb
    return documents

def search(user_query,documents,top_k=3):
    query_vector = get_embedding(user_query)
    results = []
    for doc in documents:
        score = cosine_similarity(query_vector,doc["vector"])
        results.append(
            {
                "score" : score,
                "source" : doc["source"],
                "text" : doc["text"],
                "size" : len(doc["text"])

            }
        )
    results.sort(key = lambda x : x["score"], reverse = True)
    return results[:top_k]

def test(user_query,documents,top_k=3):
    print(f"\n User Query: {user_query}")
    results = search(user_query,documents,top_k=3)
    for r in results:
        print(f"{r['score']} matching score with {r['source']} of length {r['size']}")

documents = load_documents()
documents = add_embeddings(documents)

user_query = "When the payment service was down for 47 minutes"
test(user_query,documents,3)
