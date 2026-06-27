import os
import streamlit as st
from dotenv import load_dotenv

from langchain_community.vectorstores import FAISS
from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI,
)

# ----------------------------------------------------
# Page Configuration
# ----------------------------------------------------

st.set_page_config(
    page_title="Medical Health Assistant",
    page_icon="🏥",
    layout="wide"
)

# ----------------------------------------------------
# Custom CSS
# ----------------------------------------------------
st.markdown("""
<style>

/* Main Background */

.stApp{
background: linear-gradient(135deg,#EEF2FF,#E0F7FA,#F8FAFC);
}

/* Main Container */

.block-container{
padding-top:2rem;
padding-bottom:2rem;
}

/* Sidebar */

section[data-testid="stSidebar"]{

background: rgba(255,255,255,0.55);

backdrop-filter: blur(20px);

-webkit-backdrop-filter: blur(20px);

border-right:1px solid rgba(255,255,255,0.4);

}

/* Header */

h1{

text-align:center;

color:#1E3A8A;

font-weight:800;

}

/* Cards */

div[data-testid="stMetric"]{

background:rgba(255,255,255,0.45);

backdrop-filter:blur(20px);

border-radius:18px;

padding:18px;

border:1px solid rgba(255,255,255,.4);

box-shadow:0 8px 32px rgba(31,38,135,.15);

}

/* Chat Input */

/* Input Box */

[data-testid="stChatInput"]){

background:rgba(255,255,255,.55);

backdrop-filter:blur(18px);

border-radius:20px;

}

/* Buttons */

.stButton>button{

background:rgba(255,255,255,.45);

border:1px solid rgba(255,255,255,.5);

border-radius:12px;

color:#0F172A;

font-weight:600;

transition:.3s;

}

.stButton>button:hover{

background:#2563EB;

color:white;

}

/* Info Box */

.stAlert{

background:rgba(255,255,255,.45);

backdrop-filter:blur(15px);

border-radius:18px;

}

</style>
""",unsafe_allow_html=True)
# ----------------------------------------------------
# Load Environment
# ----------------------------------------------------

load_dotenv()

# ----------------------------------------------------
# Embeddings
# ----------------------------------------------------

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    google_api_key=os.getenv("GOOGLE_API_KEY")
)

# ----------------------------------------------------
# Load FAISS
# ----------------------------------------------------

vectorstore = FAISS.load_local(
    "faiss_index",
    embeddings,
    allow_dangerous_deserialization=True
)

# ----------------------------------------------------
# Gemini Model
# ----------------------------------------------------

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.2,
    google_api_key=os.getenv("GOOGLE_API_KEY")
)

# ----------------------------------------------------
# Sidebar
# ----------------------------------------------------

with st.sidebar:

    st.title("🏥 Health Assistant")

    st.success("🟢 Online")

    st.divider()

    st.subheader("AI Model")
    st.info("Gemini 2.5 Flash")

    st.subheader("Embeddings")
    st.info("Gemini Embedding")

    st.subheader("Vector Database")
    st.info("FAISS")

    st.divider()

    if st.button("🗑 Clear Chat"):

        st.session_state.messages=[]

        st.rerun()

# ----------------------------------------------------
# Header
# ----------------------------------------------------

st.markdown("""
<h1>
🏥 Welcome Back
</h1>

<p style='text-align:center;
color:gray;
font-size:18px;'>

Powered by
<b>Gemini • LangChain • FAISS</b>

</p>
""",unsafe_allow_html=True)
# ----------------------------------------------------
# Metrics
# ----------------------------------------------------

c1,c2,c3 = st.columns(3)

c1.metric("📄 Documents","1")

c2.metric("⚡ Vector DB","FAISS")

c3.metric("🤖 AI Model","Gemini 2.5 Flash")

st.divider()

# ----------------------------------------------------
# Welcome Message
# ----------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages=[]

if len(st.session_state.messages)==0:

    st.info("""
## 👋 Welcome!

Try asking questions like:

- What are fever symptoms?
- When should I consult a physician?
- How should I treat a cough?
- What medicines are mentioned?

""")

# ----------------------------------------------------
# Display Chat
# ----------------------------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

# ----------------------------------------------------
# RAG Function
# ----------------------------------------------------

def get_answer(query):

    docs = vectorstore.similarity_search(query,k=2)

    if len(docs)==0:

        return "I couldn't find this information in the medical guidelines."

    context="\n\n".join(
        [doc.page_content for doc in docs]
    )

    prompt=f"""
You are an AI Medical Assistant.

Answer ONLY from the context below.

If the answer is not found in the context,
reply:

'I couldn't find this information in the medical guidelines.'

Context:

{context}

Question:

{query}
"""

    try:

        response=llm.invoke(prompt)

        return response.content

    except Exception as e:

        return f"❌ {str(e)}"

# ----------------------------------------------------
# Chat Input
# ----------------------------------------------------

if prompt:=st.chat_input("Ask your medical question..."):

    st.session_state.messages.append(
        {
            "role":"user",
            "content":prompt
        }
    )

    with st.chat_message("user"):

        st.markdown(prompt)

    with st.chat_message("assistant"):

        with st.spinner("🔍 Searching Medical Guidelines..."):

            answer=get_answer(prompt)

            st.markdown(answer)

            st.caption("📚 Source : medical_guidelines.txt")

    st.session_state.messages.append(
        {
            "role":"assistant",
            "content":answer
        }
    )
    st.markdown("""
        <div style="
            position:fixed;
            bottom:10px;
            left:50%;
            transform:translateX(-50%);
            font-size:14px;
            color:#555;
        ">
        ❤️ Created by <b>B9 Gopalakrishnan</b>
        </div>
        """, unsafe_allow_html=True)