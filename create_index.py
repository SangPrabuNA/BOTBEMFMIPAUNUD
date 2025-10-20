import os
from uuid import uuid4
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

# --- Konfigurasi ---
# Path ke file sumber pengetahuan Anda.
DATA_SOURCE_PATH = "data_bem.txt"
# Path tempat menyimpan folder indeks.
INDEX_SAVE_PATH = "faiss_index"
# Model embedding yang akan digunakan.
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

def create_vector_database():
    """
    Fungsi utama untuk membaca data, membaginya menjadi beberapa bagian (chunks),
    membuat embedding, dan menyimpan database vektor ke disk.
    """
    print("--- Memulai Proses Pembuatan Indeks Vektor ---")

    # 1. Memuat Data dari File Teks
    if not os.path.exists(DATA_SOURCE_PATH):
        print(f"Error: File sumber data '{DATA_SOURCE_PATH}' tidak ditemukan.")
        return

    print(f"Membaca data dari '{DATA_SOURCE_PATH}'...")
    with open(DATA_SOURCE_PATH, "r", encoding="utf-8") as f:
        text_content = f.read()

    # 2. Memecah Teks menjadi Chunks
    print("Membagi teks menjadi beberapa bagian (chunks)...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    chunks = splitter.split_text(text_content)
    
    # Mengubah setiap chunk menjadi objek Document LangChain
    docs = [Document(page_content=chunk, metadata={"source": DATA_SOURCE_PATH}) for chunk in chunks]
    print(f"Total chunks yang dibuat: {len(docs)}")

    # 3. Membuat Embeddings dan Menyimpan ke FAISS
    try:
        print(f"Menginisialisasi model embedding: '{EMBEDDING_MODEL}'...")
        embedding_model = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
        
        print("Membuat database vektor FAISS dari dokumen...")
        vector_db = FAISS.from_documents(docs, embedding_model)
        
        # 4. Menyimpan Indeks ke Disk
        print(f"Menyimpan indeks ke folder '{INDEX_SAVE_PATH}'...")
        vector_db.save_local(INDEX_SAVE_PATH)
        
        print("\n--- Proses Pembuatan Indeks Vektor Selesai! ---")
        print(f"Database vektor Anda telah disimpan di folder '{INDEX_SAVE_PATH}'.")

    except Exception as e:
        print(f"\nTerjadi error saat membuat embedding: {e}")
        print("Pastikan Anda memiliki koneksi internet untuk mengunduh model embedding saat pertama kali dijalankan.")

if __name__ == "__main__":
    create_vector_database()

