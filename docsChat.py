#ollama pull nomic-embed-text
#pip install ollama chromadb sentence-transformers streamlit pymupdf langchain-community tokenizer

import tempfile
import torch
torch.classes.__path__ = []
import warnings
warnings.filterwarnings("ignore")
import streamlit as st
import chromadb
import ollama
from chromadb.utils.embedding_functions.ollama_embedding_function import OllamaEmbeddingFunction
from sentence_transformers import CrossEncoder

# System Prompt
system_prompt = """
You are an AI assistant tasked with providing detailed answers based solely on the given context. 
Your goal is to analyze the information provided and formulate a comprehensive, well-structured response to the question.

Context will be passed as "Context:"
User question will be passed as "Question:"

To answer the question:
1. Thoroughly analyze the context, identifying key information relevant to the question.
2. Organize your thoughts and plan your response to ensure a logical flow of information.
3. Formulate a detailed answer that directly addresses the question, using only the information provided in the context.
4. Ensure your answer is comprehensive, covering all relevant aspects found in the context.
5. If the context doesn't contain sufficient information to fully answer the question, state this clearly in your response.

Format your response as follows:
1. Use clear, concise language.
2. Organize your answer into paragraphs for readability.
3. Use bullet points or numbered lists where appropriate to break down complex information.
4. If relevant, include any headings or subheadings to structure your response.
5. Ensure proper grammar, punctuation, and spelling throughout your answer.

Important: Base your entire response solely on the information provided in the context. Do not include any external knowledge or assumptions not present in the given text.
"""

# Function to configure the app
def configure_app():
    """Configures the Streamlit application."""
    st.set_page_config(page_title="Multi-TXT Chat with Ollama")

# Function to process uploaded TXT files
def process_documents(uploaded_files):
    """Processes multiple uploaded TXT files by converting them to text chunks."""
    all_documents = {}
    for uploaded_file in uploaded_files:
        temp_file = tempfile.NamedTemporaryFile("wb", suffix=".txt", delete=False)
        temp_file.write(uploaded_file.read())
        temp_file.close()

        with open(temp_file.name, "r", encoding="utf-8") as file:
            content = file.read()

        splits = split_text(content)
        all_documents[uploaded_file.name] = splits
    return all_documents

# Function to split text into manageable chunks
def split_text(text, chunk_size=400, chunk_overlap=100):
    """Splits text into chunks for vector storage."""
    splits = []
    words = text.split()
    for i in range(0, len(words), chunk_size - chunk_overlap):
        splits.append(" ".join(words[i : i + chunk_size]))
    return splits

# Function to retrieve or create a ChromaDB vector collection
def get_vector_collection():
    """Gets or creates a ChromaDB collection for vector storage."""
    ollama_ef = OllamaEmbeddingFunction(
        url="http://localhost:11434/api/embeddings",
        model_name="nomic-embed-text:latest",
    )
    chroma_client = chromadb.PersistentClient(path="./docs-rag-chroma")
    return chroma_client.get_or_create_collection(
        name="rag_app_chromadb",
        embedding_function=ollama_ef,
        metadata={"hnsw:space": "cosine"},
    )

# Function to add text chunks to the vector collection
def add_to_vector_collection(doc_splits):
    """Adds all text chunks to a vector collection."""
    collection = get_vector_collection()
    for file_name, splits in doc_splits.items():
        documents, ids = [], []
        for idx, split in enumerate(splits):
            documents.append(split)
            ids.append(f"{file_name}_{idx}")
        collection.upsert(documents=documents, ids=ids)
    st.success("All data added to the vector store!")

# Function to query the vector collection
def query_collection_multiple(prompt, n_results=10):
    """Queries the vector collection and returns relevant documents."""
    collection = get_vector_collection()
    results = collection.query(query_texts=[prompt], n_results=n_results)
    return results

# Function to re-rank documents using cross-encoder
def re_rank_cross_encoders(prompt, documents):
    """Re-ranks documents using a cross-encoder model for more accurate relevance scoring."""
    relevant_text = ""
    relevant_text_ids = []

    encoder_model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    ranks = encoder_model.rank(prompt, documents, top_k=3)
    for rank in ranks:
        relevant_text += documents[rank["corpus_id"]]
        relevant_text_ids.append(rank["corpus_id"])

    return relevant_text, relevant_text_ids

# Function to call the language model
def call_llm(context, prompt):
    """Calls the language model with context and prompt to generate a response."""
    response = ollama.chat(
        model="llama3.2:3b",
        stream=True,
        messages=[
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": f"Context: {context}, Question: {prompt}",
            },
        ],
    )
    for chunk in response:
        if not chunk["done"]:
            yield chunk["message"]["content"]
        else:
            break

# Main application logic
if __name__ == "__main__":
    configure_app()
    
    with st.sidebar:
        uploaded_files = st.file_uploader(
            "📑 Upload Multiple TXT Files for QnA", type=["txt"], accept_multiple_files=True
        )
        process = st.button("⚡️ Process TXT Files")
        if uploaded_files and process:
            normalized_files = {file.name: file for file in uploaded_files}
            all_splits = process_documents(normalized_files.values())
            add_to_vector_collection(all_splits)
    
    st.header("🗣️ Multi-TXT Chat Q&A")
    prompt = st.chat_input("**Ask a question related to your text files:**")
    # ask = st.button("🔥 Ask")
    
    if prompt:
        results = query_collection_multiple(prompt)
        context = results.get("documents")[0]
        relevant_text, relevant_text_ids = re_rank_cross_encoders(prompt, context)
        response = call_llm(context=relevant_text, prompt=prompt)
        st.write_stream(response)