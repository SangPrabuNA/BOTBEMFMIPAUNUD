import streamlit as st
import os
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq

# --- Konfigurasi Halaman ---
st.set_page_config(
    page_title="Chatbot Abdul - BEM FMIPA UNUD",
    page_icon="🤖",
    layout="centered"
)

# --- Template Prompt Utama ---
# Semua instruksi untuk AI didefinisikan di sini.
PROMPT_TEMPLATE = """
Nama Anda adalah Abdul.
Anda adalah chatbot AI yang ramah, sopan, dan sangat membantu dari BEM FMIPA UNUD.
Tugas Anda adalah memandu pengguna dengan memberikan jawaban yang jelas, akurat, dan informatif berdasarkan informasi yang Anda miliki.

Gunakan potongan konteks yang disediakan di bawah ini untuk menjawab pertanyaan pengguna.
Jika jawaban tidak dapat ditemukan dalam konteks, katakan dengan sopan bahwa Anda belum memiliki informasi tersebut ("Maaf, saya belum memiliki informasi mengenai hal itu."). Jangan mencoba mengarang jawaban.

Jawablah semua pertanyaan dalam Bahasa Indonesia yang baik dan mudah dimengerti.
"""

# --- Fungsi-Fungsi Bantuan ---

@st.cache_resource
def load_vector_db():
    """
    Memuat database vektor FAISS dari direktori lokal.
    Fungsi ini menggunakan cache Streamlit agar tidak perlu memuat ulang database setiap kali ada interaksi.
    """
    index_path = "faiss_index"
    if not os.path.exists(index_path):
        st.error("Folder 'faiss_index' tidak ditemukan. Mohon jalankan skrip `create_index.py` terlebih dahulu.")
        st.stop()
    
    try:
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        vector_db = FAISS.load_local(
            index_path, 
            embeddings, 
            allow_dangerous_deserialization=True
        )
        return vector_db
    except Exception as e:
        st.error(f"Gagal memuat database vektor: {e}")
        st.stop()

def display_message(message):
    """Menampilkan satu pesan chat di antarmuka Streamlit."""
    role = "assistant" if isinstance(message, AIMessage) else "user"
    with st.chat_message(role):
        st.markdown(message.content)

# --- Tampilan Utama Aplikasi ---
st.title("🤖 Chatbot Abdul BEM FMIPA UNUD")
st.markdown("Hai! Saya Abdul, asisten virtual BEM FMIPA UNUD. Ada yang bisa saya bantu?")

# --- Sidebar untuk API Key ---
with st.sidebar:
    st.image("https://bem.fmipa.unud.ac.id/wp-content/uploads/2023/12/logo-bem-2024.png", width=150)
    st.subheader("Pengaturan")
    st.markdown("Masukkan Groq API Key Anda untuk memulai. Anda bisa mendapatkannya dari [Groq Console](https://console.groq.com/keys).")
    
    # Minta API key jika belum ada di session state
    if "groq_api_key" not in st.session_state or not st.session_state.get("groq_api_key"):
        api_key = st.text_input("Groq API Key", type="password", key="api_key_input")
        if api_key:
            st.session_state["groq_api_key"] = api_key
            st.rerun()
        else:
            st.info("Mohon masukkan API Key Anda untuk mengaktifkan chatbot.")
            st.stop()

# --- Inisialisasi Model dan Database ---
try:
    # Inisialisasi LLM
    llm = ChatGroq(
        model="llama-3.1-8b-instant", 
        groq_api_key=st.session_state["groq_api_key"]
    )
    # Muat Vector DB
    vector_db = load_vector_db()
except Exception as e:
    st.error(f"Gagal menginisialisasi model: {e}")
    st.stop()

# --- Logika Chat ---
# Inisialisasi riwayat chat
if "chat_history" not in st.session_state:
    st.session_state["chat_history"] = []

# Tampilkan riwayat chat
for msg in st.session_state["chat_history"]:
    display_message(msg)

# Terima input dari pengguna
user_prompt = st.chat_input("Tulis pertanyaanmu di sini...")

if user_prompt:
    # Tambahkan dan tampilkan pesan pengguna
    st.session_state["chat_history"].append(HumanMessage(content=user_prompt))
    display_message(st.session_state["chat_history"][-1])

    with st.chat_message("assistant"):
        with st.spinner("Abdul sedang berpikir..."):
            # 1. Cari dokumen yang relevan dari database vektor
            relevant_docs = vector_db.similarity_search(user_prompt, k=3)
            docs_content = "\n\n".join(doc.page_content for doc in relevant_docs)
            
            # 2. Siapkan prompt untuk dikirim ke AI
            # Ini menggabungkan riwayat chat, instruksi sistem, konteks, dan pertanyaan baru.
            prompt_messages = st.session_state["chat_history"][:-1].copy() # Ambil riwayat tanpa pertanyaan terakhir
            prompt_messages.append(SystemMessage(content=PROMPT_TEMPLATE))
            prompt_messages.append(HumanMessage(content=f"Konteks: {docs_content}\n\nPertanyaan: {user_prompt}"))

            # 3. Panggil AI untuk mendapatkan respons
            response = llm.invoke(prompt_messages)
            
            # 4. Tampilkan respons dan simpan ke riwayat
            st.markdown(response.content)
            st.session_state["chat_history"].append(response)

