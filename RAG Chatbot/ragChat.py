import streamlit as st
from openai import OpenAI
import chromadb
from sentence_transformers import SentenceTransformer
import PyPDF2
import os


st.sidebar.title("API CONFIGURATION")

api_key = st.sidebar.text_input(
    "Enter your OpenAI API Key:",
    type="password",
    help="Get your API key from https://platform.openai.com/account/api-keys",
)

if not api_key:
    st.error("Please enter your OpenAI Key in sidebar to continue.")
    st.stop()

os.environ["OPENAI_API_KEY"] = api_key
client = OpenAI(api_key=api_key)


st.title("📘 RAG Powered AI Chatbot")
st.write("Upload your documents (TXT or PDF) and ask questions!")


embed_model = SentenceTransformer("all-MiniLM-L6-v2")

def embed(texts):
    return embed_model.encode(texts).tolist()


try:
    chroma_client = chromadb.Client()

    try:
        chroma_client.delete_collection("docs")
    except:
        pass

    collection = chroma_client.create_collection("docs")

except Exception as e:
    st.error(f"Error Setting Up ChromaDB: {str(e)}")
    st.stop()


def extract_text_from_pdf(upload_file):
    reader = PyPDF2.PdfReader(upload_file)
    pdf_text = ""
    for page in reader.pages:
        pdf_text += page.extract_text() or ""
    return pdf_text


upload_file = st.file_uploader("Upload a document", type=["txt", "pdf"])

if upload_file:
    try:
        if upload_file.type == "text/plain":
            text = upload_file.read().decode("utf-8")

        elif upload_file.type == "application/pdf":
            text = extract_text_from_pdf(upload_file)

        else:
            st.error("Only TXT + PDF supported.")
            st.stop()

        collection.add(
            documents=[text],
            embeddings=embed([text]),
            ids=["doc1"]
        )

        st.success("✅ Document added to database!")

    except Exception as e:
        st.error(f"Error adding document: {str(e)}")


user_question = st.text_input("Ask a question based on document:")


if st.button("Ask"):
    if collection.count() == 0:
        st.warning("⚠ Please upload a document first!")
    else:
        try:
            results = collection.query(
                query_embeddings=embed([user_question]),
                n_results=1
            )

            context = results["documents"][0][0] if results["documents"] else ""

            prompt = f"""
            You are a helpful assistant. Use the context below to answer the question.

            Context: {context}
            Question: {user_question}
            Answer:
            """

            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "You are a knowledgeable AI tutor."},
                    {"role": "user", "content": prompt}
                ]
            )

            answer = response.choices[0].message.content

            st.write("### ✅ Answer:")
            st.write(answer)

        except Exception as e:
            st.error(f"Error generating response: {str(e)}")
