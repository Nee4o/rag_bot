from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings
import os
import shutil

DB_DIR = "./chroma_db"
TRACKER_FILE = "last_processed_file.txt"


def load_document(path):
    loader = PyPDFLoader(path)
    data = loader.load()
    return data


def split_text(pages):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500, chunk_overlap=50, length_function=len, add_start_index=True
    )

    chunks = text_splitter.split_documents(pages)
    return chunks


def create_vector_db(path, chunks):

    embeddings = OllamaEmbeddings(model="mxbai-embed-large")

    last_file = ""
    if os.path.exists(TRACKER_FILE):
        with open(TRACKER_FILE, "r", encoding="utf-8") as f:
            last_file = f.read().strip()

    if last_file == path and os.path.exists(DB_DIR):
        print("✅ Эта книга уже проанализирована. Загружаю базу...")
        return Chroma(persist_directory=DB_DIR, embedding_function=embeddings)

    print("🆕 Новая книга! Начинаю процесс обработки...")

    if os.path.exists(DB_DIR):
        shutil.rmtree(DB_DIR)

    chunks = split_text(chunks)

    vector_db = Chroma.from_documents(
        documents=chunks, embedding=embeddings, persist_directory=DB_DIR
    )

    with open(TRACKER_FILE, "w", encoding="utf-8") as f:
        f.write(path)
    return vector_db


def search_in_db(query):

    embeddings = OllamaEmbeddings(model="mxbai-embed-large")
    db = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)

    docs = db.similarity_search(query, k=3)

    return docs


import ollama


def ask_question(query):

    context_docs = search_in_db(query)

    context_text = ""
    sources = []

    for doc in context_docs:
        page_num = doc.metadata.get("page", "Неизвестно")

        if isinstance(page_num, int):
            page_num += 1

        context_text += (
            f"\n---\nОТРЫВОК ИЗ КНИГИ (Стр. {page_num}):\n{doc.page_content}\n"
        )
        sources.append(str(page_num))

    unique_sources = ", ".join(sorted(list(set(sources))))

    prompt = f"""
    Ты — ассистент, который отвечает строго по книге.
    Используй предоставленный ТЕКСТ, чтобы ответить на ВОПРОС.
    В конце ответа ОБЯЗАТЕЛЬНО напиши: "Источник: страницы [номера страниц]".
    
    ТЕКСТ:
    {context_text}
    
    ВОПРОС:
    {query}
    """

    response = ollama.generate(model="llama3.1:8b", prompt=prompt)
    return response["response"]
