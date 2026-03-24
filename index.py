import os
from dotenv import load_dotenv
import faiss
import numpy as np
from openai import AzureOpenAI

# =========================
# 1. Load Environment
# =========================
load_dotenv()

client = AzureOpenAI(
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    api_version="2024-02-01",
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT")
)

CHAT_DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT")
EMBEDDING_DEPLOYMENT = os.getenv("AZURE_EMBEDDING_DEPLOYMENT")

# =========================
# 2. Sample Enterprise Data
# =========================
documents = [
    "Company policy: Employees must work 8 hours per day.",
    "Leave policy: Employees get 20 annual leave days.",
    "Security policy: Use VPN for remote access.",
    "IT policy: Password must be changed every 90 days."
]

# =========================
# 3. Create Embeddings
# =========================
def get_embedding(text):
    response = client.embeddings.create(
        model=EMBEDDING_DEPLOYMENT,
        input=text
    )
    return response.data[0].embedding

embeddings = np.array([get_embedding(doc) for doc in documents]).astype("float32")

# =========================
# 4. Store in Vector DB (FAISS)
# =========================
dimension = len(embeddings[0])
index = faiss.IndexFlatL2(dimension)
index.add(embeddings)

# =========================
# 5. Retrieve Relevant Docs
# =========================
def retrieve(query, k=2):
    query_embedding = np.array([get_embedding(query)]).astype("float32")
    distances, indices = index.search(query_embedding, k)
    return [documents[i] for i in indices[0]]

# =========================
# 6. Generate Answer (RAG)
# =========================
def ask_question(query):
    context = retrieve(query)

    prompt = f"""
    You are an enterprise assistant.
    Use the following context to answer:

    Context:
    {context}

    Question:
    {query}
    """

    response = client.chat.completions.create(
        model=CHAT_DEPLOYMENT,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2
    )

    return response.choices[0].message.content

# =========================
# 7. Run Chat Loop
# =========================
if __name__ == "__main__":
    print("Enterprise AI Assistant (RAG System)")
    print("Type 'exit' to quit\n")

    while True:
        query = input("Ask: ")
        if query.lower() == "exit":
            break

        answer = ask_question(query)
        print("\nAnswer:", answer, "\n")