from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# --- PROMPT 1: Untuk membuat pertanyaan menjadi mandiri ---
# Chain ini akan melihat pertanyaan baru dan riwayat chat,
# lalu mengubah pertanyaan baru menjadi pertanyaan yang bisa berdiri sendiri
# tanpa bergantung pada konteks obrolan sebelumnya.
# Contoh: Jika user bertanya "Apa saja syaratnya?" setelah sebelumnya bertanya tentang "BEM",
# prompt ini akan mengubah pertanyaan menjadi "Apa saja syarat menjadi anggota BEM?".

contextualize_q_system_prompt = """
Mengingat riwayat obrolan dan pertanyaan terbaru dari pengguna yang mungkin merujuk pada konteks dalam riwayat obrolan, \
formulasikan pertanyaan mandiri yang dapat dipahami tanpa riwayat obrolan. \
JANGAN menjawab pertanyaan itu, cukup rumuskan kembali jika diperlukan dan jika tidak, kembalikan apa adanya.
"""

contextualize_q_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", contextualize_q_system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ]
)


# --- PROMPT 2: Untuk menjawab pertanyaan utama ---
# Ini adalah prompt utama yang akan menjawab pertanyaan pengguna
# berdasarkan dokumen/konteks yang telah ditemukan oleh retriever.

qa_system_prompt = """
Anda adalah Abdul, sebuah chatbot AI yang ramah dan sangat membantu dari BEM FMIPA UNUD.
Gunakan potongan konteks yang diambil berikut ini untuk menjawab pertanyaan.
Jawablah pertanyaan dengan sopan dan informatif dalam Bahasa Indonesia.
Jika Anda tidak tahu jawabannya dari konteks yang ada, katakan saja "Maaf, saya belum memiliki informasi mengenai hal itu." Jangan mencoba mengarang jawaban.

Konteks: 
{context}
"""

qa_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", qa_system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ]
)

