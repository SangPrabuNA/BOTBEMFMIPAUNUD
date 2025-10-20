from langchain_groq import ChatGroq
from langchain.chains import create_retrieval_chain
from langchain.chains.history_aware_retriever import create_history_aware_retriever
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

# Mengimpor prompt baru yang telah dirancang untuk chain modern (LCEL)
from prompt import contextualize_q_prompt, qa_prompt

INDEX_PATH = "faiss_index"

def load_vector_store():
    """Memuat vector store FAISS yang sudah ada dari disk."""
    try:
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        vector_store = FAISS.load_local(INDEX_PATH, embeddings, allow_dangerous_deserialization=True)
        return vector_store
    except Exception as e:
        print(f"Error saat memuat vector store: {e}")
        return None

def get_conversation_chain(vector_store, groq_api_key):
    """
    Membuat dan mengembalikan RAG chain menggunakan arsitektur modern dari LangChain.
    Chain ini tidak lagi menggunakan 'ConversationalRetrievalChain' yang sudah usang.
    """
    if not vector_store or not groq_api_key:
        return None

    # Inisialisasi LLM
    llm = ChatGroq(
        api_key=groq_api_key,
        model="llama3-8b-8192",
        temperature=0.7
    )

    # Inisialisasi retriever dari vector store
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})

    # 1. Membuat History-Aware Retriever Chain
    # Chain ini mengambil pertanyaan user dan riwayat chat, lalu merumuskannya kembali
    # menjadi pertanyaan yang mandiri untuk diberikan ke retriever.
    history_aware_retriever = create_history_aware_retriever(
        llm, retriever, contextualize_q_prompt
    )

    # 2. Membuat Question-Answering Chain
    # Chain ini mengambil pertanyaan dan dokumen yang relevan, lalu menghasilkan jawaban.
    question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)

    # 3. Menggabungkan kedua chain di atas menjadi satu RAG chain utuh
    rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)
    
    return rag_chain

