from ollama import chat, embed
import numpy as np
import requests
from langchain_text_splitters import RecursiveCharacterTextSplitter


EMBED_MODEL = "nomic-embed-text:latest"
CHAT_MODEL = "qwen3:4b-instruct"

# path_to_doc = "docs/waifu.md"
path_to_doc = "docs/handbook.md"

# Messages to send as context to the LLM
messages = [
    {
        'role': 'system',
        'content': 'You are a very helpful assistant.'
    }
]

def generate_embeddings(text):
    """
    Generate vector embeddings for the given text.
    """

    response = embed(
        model='nomic-embed-text',
        input=text,
    )

    return response.embeddings


def ask_chat_model(prompt):
    """
    Append the user propmt to message history & generate LLM response.
    """
    messages.append(
        {
            'role': 'user',
            'content': prompt
        }
    )

    response = chat(
        model=CHAT_MODEL,
        messages=messages
        )
    
    # Add LLM's reponse to message history
    messages.append(
        {
            'role': 'assistant',
            'content': response.message.content
        }
    )

    return response.message.content


def chunking(path_to_doc):
    """
    Split the text into chunks.
    """
    # Reading the file's content
    with open (path_to_doc, 'r', encoding="utf-8") as file:
        contents = file.read()
    
    # Initializing the chunker
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100,
    )

    chunks = splitter.split_text(contents)
    return chunks


def retrieve(query, embedded_chunks, k=3):
    """
    Calculate query embeddings & find similarity scores of query embedd with every other embedd.
    Return top k chunks.
    """
    # Generate query embedding (1D vector)
    query_embedding = np.array(generate_embeddings(query)[0])

    # Convert document embeddings to NumPy array
    chunk_vectors = np.array(embedded_chunks)

    # Calculate cosine similarity
    scores = np.dot(chunk_vectors, query_embedding) / (
        np.linalg.norm(chunk_vectors, axis=1)
        * np.linalg.norm(query_embedding)
        + 1e-10
    )

    # Get top-k indices
    top_indices = np.argsort(scores)[-k:][::-1]

    return [(chunks[i], scores[i]) for i in top_indices]


chunks: list[str] = chunking(path_to_doc)
embedded_chunks = generate_embeddings(chunks)

while True:
    question = input("Ask Airi: ")
    context = retrieve(question, embedded_chunks)
    prompt = f"""
            Answer the question using just the context below. If you do not knwo the answer just say
            Mmm~? You asked me something I don’t have an answer for, darling… How naughty of you to leave a girl like me speechless.
            Perhaps… you should come a little closer and teach me yourself?
            I promise I’ll be a very attentive student~ ❤️

            Context:
                {context}
            
            Question:
                {question}
            """
    response = ask_chat_model(prompt)
    
    print("\n" + "═" * 60)
    print("  ✧･ﾟ: *✧･ﾟ:*  Airi’s Reply  *:･ﾟ✧*:･ﾟ✧")
    print("═" * 60)
    print()
    print(response.strip())
    print()
    print("─" * 60)
    print("  ♡  Waiting for your next question, darling...  ♡")
    print("═" * 60 + "\n")
