import os
from dotenv import load_dotenv

from langchain_community.vectorstores import FAISS
from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI,
)

# ==========================================================
# Load Environment Variables
# ==========================================================

load_dotenv()

# ==========================================================
# Initialize Gemini Embeddings
# ==========================================================

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    google_api_key=os.getenv("GOOGLE_API_KEY")
)

# ==========================================================
# Load FAISS Vector Database
# ==========================================================

vectorstore = FAISS.load_local(
    "faiss_index",
    embeddings,
    allow_dangerous_deserialization=True
)

# ==========================================================
# Initialize Gemini LLM
# ==========================================================

llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash",
    temperature=0.2,
    google_api_key=os.getenv("GOOGLE_API_KEY")
)

# ==========================================================
# Function to Get Answer
# ==========================================================

def get_answer(query):

    # Retrieve top 2 relevant chunks
    docs = vectorstore.similarity_search(query, k=2)

    if not docs:
        return "❌ I couldn't find this information in the medical guidelines."

    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    prompt = f"""
You are a professional AI Medical Assistant.

Answer ONLY from the context below.

If the answer is not available in the context,
reply exactly:

"I couldn't find this information in the medical guidelines."

-------------------------

Context:

{context}

-------------------------

Question:

{query}

-------------------------

Answer:
"""

    try:

        response = llm.invoke(prompt)

        return response.content

    except Exception as e:

        return f"❌ Error: {e}"


# ==========================================================
# Console Chat
# ==========================================================

print("=" * 60)
print("🏥 Medical Health Assistant")
print("Powered by Gemini + FAISS + LangChain")
print("=" * 60)

while True:

    question = input("\n👤 You : ")

    if question.lower() in ["quit", "exit"]:

        print("\n👋 Thank you for using Medical Health Assistant.")
        break

    answer = get_answer(question)

    print("\n🤖 Assistant:\n")

    print(answer)