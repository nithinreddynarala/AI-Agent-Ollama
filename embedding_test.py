import os
from openai import OpenAI 
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(
    base_url = os.getenv("BASE_URL"),
    api_key = os.getenv("API_KEY")
)

response = client.embeddings.create(
    model = os.getenv("MODEL"),
    input = ["python is a programming language", "He is a good coder"]
)

for i,emb in enumerate(response.data):
    print(f"The len of {i} emb is {len(emb.embedding)}")
    print(emb.embedding[:5])