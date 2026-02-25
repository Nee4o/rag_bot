import os
import tkinter as tk
from tkinter import filedialog
from logic import load_document, split_text, create_vector_db, ask_question


def select_file():
    root = tk.Tk()
    root.withdraw()
    file_path = filedialog.askopenfilename(
        title="Выберите книгу в формате PDF", filetypes=[("PDF files", "*.pdf")]
    )
    return file_path


def main():
    print("--- ДОБРО ПОЖАЛОВАТЬ В RAG-БОТ ---")
    path = select_file()
    if not path:
        print("Файл не выбран. Выход...")
        return
    print(f"Выбран файл: {os.path.basename(path)}")

    pages = load_document(path)
    chunks = split_text(pages)
    db = create_vector_db(path, chunks)

    print("\nБот готов к работе! Пиши 'выход', чтобы закончить.\n")

    while True:
        query = input("Твой вопрос по книге: ")

        if query.lower() in ["выход", "exit", "quit"]:
            break

        if not query.strip():
            continue

        answer = ask_question(query)
        print(f"\n🤖 ОТВЕТ:\n{answer}\n")
        print("-" * 30)


if __name__ == "__main__":
    main()
