import streamlit as st
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# --- 1. Konfigurasi dan Inisialisasi Model ---

def initialize_llm():
    """
    Menginisialisasi model bahasa Groq dengan API key.
    Mengembalikan objek LLM atau None jika gagal.
    """
    # Masukkan API key Anda langsung sebagai string di bawah ini.
    # Ganti tulisan "MASUKKAN_API_KEY_GROQ_ANDA_DI_SINI" dengan API key Anda.
    groq_api_key = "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"

    # --- TAMBAHAN KODE DEBUG ---
    # Baris ini akan mencetak 4 karakter terakhir API key Anda ke terminal.
    # Ini untuk memastikan file yang benar sedang dijalankan dengan key yang benar.
    print("--- DEBUG INFO ---")
    if groq_api_key and groq_api_key != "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":
        print(f"Mencoba inisialisasi dengan API Key yang berakhiran: ...{groq_api_key[-4:]}")
    else:
        print("API Key belum dimasukkan atau masih menggunakan placeholder.")
    print("--------------------")
    # --- AKHIR KODE DEBUG ---

    try:
        if not groq_api_key or groq_api_key == "MASUKKAN_API_KEY_GROQ_ANDA_DI_SINI":
            st.error("API Key Groq belum diatur. Harap edit file ini dan masukkan API key Anda.")
            return None
        
        llm = ChatGroq(model_name="llama-3.1-8b-instant", groq_api_key=groq_api_key)
        return llm
    except Exception as e:
        # --- TAMBAHAN KODE DEBUG ---
        # Mencetak error lengkap ke terminal untuk diagnosis.
        print(f"--- ERROR LENGKAP --- \n{e}\n---------------------")
        st.error(f"Gagal menginisialisasi model Groq. Pastikan API key Anda valid. Error: {e}")
        return None

# --- 2. Logika Chatbot (Prompt dan Chain) ---

def create_chatbot_chain(llm):
    """
    Membuat LangChain chain dengan prompt yang disesuaikan untuk persona Abdul.
    """
    if not llm:
        return None

    # Prompt Template untuk persona "Abdul"
    prompt_template = ChatPromptTemplate.from_messages(
        [
            ("system", "Anda adalah asisten AI bernama Abdul. Anda bertugas memberikan informasi yang akurat dan ramah mengenai Badan Eksekutif Mahasiswa (BEM) Fakultas Matematika dan Ilmu Pengetahuan Alam (FMIPA) Universitas Udayana (UNUD). Jawablah semua pertanyaan seputar BEM FMIPA UNUD dengan jelas."),
            ("human", "{user_input}"),
        ]
    )
    
    output_parser = StrOutputParser()
    
    return prompt_template | llm | output_parser

# --- 3. Antarmuka Pengguna (UI) Streamlit ---

def setup_ui():
    """
    Mengatur konfigurasi halaman dan judul aplikasi Streamlit, termasuk logo.
    """
    st.set_page_config(page_title="Info BEM FMIPA UNUD", page_icon="💡", layout="centered")
    st.title("💡 Chatbot BEM FMIPA UNUD")
    
    # --- TAMBAHAN UNTUK LOGO ---
    # Ganti 'nama_file_logo_anda.png' dengan nama file logo Anda
    # Pastikan file logo berada di folder yang sama dengan app.py
    logo_path = 'LogoBEMFMIPA.png' 
    
    # Periksa apakah file logo ada sebelum mencoba menampilkannya
    try:
        if st.file_uploader: # Hanya untuk menghindari error saat tidak ada file_uploader
             st.image(logo_path, width=150) # Anda bisa mengatur lebar sesuai keinginan
    except FileNotFoundError:
        st.warning(f"File logo '{logo_path}' tidak ditemukan. Pastikan nama file dan lokasinya sudah benar.")
    except Exception as e:
        st.error(f"Gagal memuat logo: {e}")
    # --- AKHIR TAMBAHAN LOGO ---

    st.subheader("Tanya Jawab bersama Abdul")
    st.caption("Ditenagai oleh Groq & LangChain")

def initialize_chat_history():
    """
    Menginisialisasi riwayat percakapan jika belum ada.
    """
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "Halo, saya Abdul. Ada yang bisa saya bantu terkait informasi BEM FMIPA UNUD?"
            }
        ]

def display_chat_history():
    """
    Menampilkan semua pesan dari riwayat percakapan.
    """
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

def handle_user_input(chain):
    """
    Menangani input dari pengguna, memanggil chain, dan menampilkan respons.
    """
    if prompt := st.chat_input("Tanyakan sesuatu tentang BEM FMIPA UNUD..."):
        # Tambahkan dan tampilkan pesan pengguna
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Dapatkan dan tampilkan respons dari asisten
        with st.chat_message("assistant"):
            with st.spinner("Abdul sedang berpikir..."):
                if chain:
                    response = chain.invoke({"user_input": prompt})
                    st.markdown(response)
                    st.session_state.messages.append({"role": "assistant", "content": response})
                else:
                    st.error("Model tidak dapat dimuat. Silakan periksa konfigurasi API key Anda.")


# --- 4. Fungsi Utama (Main) ---

def main():
    """
    Fungsi utama untuk menjalankan seluruh alur aplikasi.
    """
    # Setup UI
    setup_ui()
    
    # Inisialisasi Model dan Chain
    llm = initialize_llm()
    chain = create_chatbot_chain(llm)
    
    # Setup dan tampilkan chat
    initialize_chat_history()
    display_chat_history()
    handle_user_input(chain)


if __name__ == "__main__":
    main()

