
import streamlit as st
import chromadb
import io
import uuid

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from groq import Groq

# PAGE SETTINGS
st.set_page_config(
    page_title="SmartStudy AI",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 SmartStudy AI")
st.subheader("Your Personal AI Study Assistant")

st.write("Upload your PDF and ask questions using AI.")

# LOAD EMBEDDING MODEL
@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

# LOAD DATABASE
@st.cache_resource
def load_database():
    return chromadb.PersistentClient(path="./chroma_db")

model = load_model()
db = load_database()

# SESSION STATE
if "collection" not in st.session_state:
    st.session_state.collection = None

if "history" not in st.session_state:
    st.session_state.history = []

# SIDEBAR
st.sidebar.header("Settings")

api_key = st.secrets["GROQ_API_KEY"]

st.sidebar.success("AI Connected Successfully")

uploaded_file = st.sidebar.file_uploader(
    "Upload PDF Notes",
    type=["pdf"]
)

# TEXT CHUNKING
def split_text(text, size=700, overlap=100):

    words = text.split()
    chunks = []

    start = 0

    while start < len(words):

        chunk = words[start:start + size]

        if chunk:
            chunks.append(" ".join(chunk))

        start += size - overlap

    return chunks

# PROCESS PDF
if uploaded_file:

    if st.sidebar.button("Process PDF"):

        try:
            reader = PdfReader(
                io.BytesIO(uploaded_file.getvalue())
            )

            documents = []
            metadata = []
            ids = []

            for page_no, page in enumerate(reader.pages):

                text = page.extract_text() or ""

                for chunk in split_text(text):

                    documents.append(chunk)

                    metadata.append({
                        "source": uploaded_file.name,
                        "page": page_no + 1
                    })

                    ids.append(str(uuid.uuid4()))

            if not documents:
                st.sidebar.error(
                    "No readable text found in PDF."
                )

            else:

                with st.spinner("Creating embeddings..."):

                    embeddings = model.encode(
                        documents,
                        show_progress_bar=False
                    ).tolist()

                    try:
                        db.delete_collection("study_material")
                    except Exception:
                        pass

                    collection = db.create_collection(
                        "study_material"
                    )

                    collection.add(
                        ids=ids,
                        documents=documents,
                        embeddings=embeddings,
                        metadatas=metadata
                    )

                    st.session_state.collection = collection
                    st.session_state.history = []

                st.sidebar.success("PDF processed successfully!")

        except Exception as e:
            st.sidebar.error(f"PDF Error: {e}")

# AI ANSWER FUNCTION
def get_answer(question, key):

    collection = st.session_state.collection

    query_embedding = model.encode(
        [question]
    ).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=min(4, collection.count())
    )

    context = "\n\n".join(
        results["documents"][0]
    )

    sources = results["metadatas"][0]

    prompt = f"""
You are SmartStudy AI, an academic assistant.

Answer using ONLY the provided document context.

If the answer is unavailable, say:
"This information is not available in the uploaded PDF."

Explain in simple language.

DOCUMENT CONTEXT:
{context}

QUESTION:
{question}
"""

    client = Groq(api_key=key)

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    answer = response.choices[0].message.content

    return answer, sources

# CHAT INTERFACE
st.divider()
st.header("💬 Ask Your Study Material")

for message in st.session_state.history:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input(
    "Ask anything from your PDF..."
)

if question:

    st.session_state.history.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):

        if not api_key:
            st.error("Enter your Groq API key first.")

        elif st.session_state.collection is None:
            st.warning("Please upload and process a PDF first.")

        else:

            try:
                with st.spinner("AI is thinking..."):

                    answer, sources = get_answer(
                        question,
                        api_key
                    )

                st.markdown(answer)

                st.markdown("**📚 Sources:**")

                for source in sources:
                    st.write(
                        f"{source['source']} - Page {source['page']}"
                    )

                st.session_state.history.append({
                    "role": "assistant",
                    "content": answer
                })

            except Exception as e:
                st.error(f"AI Error: {e}")

st.divider()

st.caption(
    "SmartStudy AI | Built with Python, RAG, LLM and ChromaDB"
)
