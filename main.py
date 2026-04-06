from src.db_management.db_manager import init_db, get_relevant_chunks
from ollama import Client
import sys


client = Client()

def llm_answer(context, query):
    prompt = f"""
You are a helpful assistant. Answer ONLY using the context.
If the answer is not in the context, say "I don't know".

Context:
{context}

Question: {query}

Answer:
"""
    response = client.chat(model="qwen2.5:3b", messages=[{"role": "user", "content": prompt}])
    return response["message"]["content"]

def main():
    if len(sys.argv) < 2:
        print("Usage: python main.py [init_db | query]")
        return
    command = sys.argv[1]
    if command == "init_db":
        init_db()
    elif command == "query":
        if len(sys.argv) < 3:
            print("Usage: python main.py query <your query here>")
            return
        query = " ".join(sys.argv[2:])
        res = get_relevant_chunks(query, n=3)
        if (len(res) == 0):
            print("No relevant chunks found.")
            return
        context_text = "\n\n--------------------------------\n\n".join([doc.page_content for doc, _score in res])
        answer = llm_answer(context_text, query)
        print(answer)


if __name__ == "__main__":
    main()
