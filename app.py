import streamlit as st
import os
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv # <-- Tambahkan ini

# --- Impor untuk RAG ---
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import TextLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter

# --- 1. Konfigurasi dan Inisialisasi Model ---

def initialize_llm():
    """
    Menginisialisasi model bahasa Groq dengan API key dari file .env.
    """
    # Muat variabel dari file .env
    load_dotenv()
    groq_api_key = os.getenv("GROQ_API_KEY") # <-- Baca dari environment

    try:
        if not groq_api_key:
            st.error("GROQ_API_KEY tidak ditemukan di file .env Anda. Harap periksa kembali.")
            return None
        return ChatGroq(model_name="llama3-8b-8192", groq_api_key=groq_api_key)
    except Exception as e:
        st.error(f"Gagal menginisialisasi model Groq. Pastikan API key Anda valid. Error: {e}")
        return None

# --- ... Sisa kode tetap sama ... ---

# --- 2. Fungsi untuk Membangun Sistem RAG ---
@st.cache_resource
def setup_rag_pipeline():
    def create_chatbot_chain(llm, retriever):
        if not llm or not retriever:
            return None
        system_prompt = (
            "Anda adalah asisten AI bernama Abdul. Anda adalah ahli mengenai BEM FMIPA UNUD.\n"
            "Jawab pertanyaan pengguna secara akurat dan ramah HANYA berdasarkan konteks yang diberikan di bawah ini.\n"
            "Jika informasi yang ditanyakan tidak ada dalam konteks, katakan dengan sopan 'Maaf, saya tidak memiliki informasi mengenai hal tersebut saat ini.' Jangan mencoba mengarang jawaban.\n\n"
            "<konteks>\n{context}\n</konteks>"
        )
        prompt = ChatPromptTemplate.from_messages(
            [("system", system_prompt), ("human", "{input}")]
        )
        question_answer_chain = create_stuff_documents_chain(llm, prompt)
        rag_chain = create_retrieval_chain(retriever, question_answer_chain)
        return rag_chain

def setup_ui():
    st.set_page_config(page_title="Info BEM FMIPA UNUD", page_icon="💡", layout="centered")
    st.title("💡 Chatbot BEM FMIPA UNUD")
    logo_path = 'LogoBEMFMIPA.png' 
    try:
        st.image(logo_path, width=150)
    except Exception:
        st.warning(f"File logo '{logo_path}' tidak ditemukan. Anda bisa mengabaikan pesan ini jika tidak ingin menggunakan logo.")
    st.subheader("Tanya Jawab bersama Abdul")
    st.caption("Ditenagai oleh Groq & LangChain")

def initialize_chat_history():
    if "messages" not in st.session_state:
        st.session_state.messages = [{"role": "assistant", "content": "Halo, saya Abdul. Ada yang bisa saya bantu terkait informasi BEM FMIPA UNUD?"}]

def display_chat_history():
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

def handle_user_input(chain):
    if prompt := st.chat_input("Tanyakan sesuatu tentang BEM FMIPA UNUD..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Abdul sedang mencari informasi..."):
                if chain:
                    response = chain.invoke({"input": prompt})
                    answer = response.get("answer", "Maaf, terjadi kesalahan saat memproses jawaban.")
                    st.markdown(answer)
                    st.session_state.messages.append({"role": "assistant", "content": answer})
                else:
                    st.error("Sistem chatbot belum siap. Periksa file basis pengetahuan dan konfigurasi.")

def main():
    setup_ui()
    llm = initialize_llm()
    retriever = setup_rag_pipeline()
    chain = create_chatbot_chain(llm, retriever)
    initialize_chat_history()
    display_chat_history()
    handle_user_input(chain)

if __name__ == "__main__":
    main()

