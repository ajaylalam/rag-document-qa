"""
rag_pipeline.py - The brain of the RAG system
This file handles everything behind the scenes:
- Reading the PDF
- Splitting it into small pieces
- Converting pieces into numbers (embeddings)
- Saving those numbers in a database (ChromaDB)
- Finding the most relevant pieces when a question is asked
- Sending those pieces + the question to the AI to get an answer
"""

# os lets us read and set environment variables (like the API key)
import os

# PyPDFLoader reads a PDF file and converts each page into text
from langchain_community.document_loaders import PyPDFLoader

# RecursiveCharacterTextSplitter cuts long text into smaller chunks
from langchain.text_splitter import RecursiveCharacterTextSplitter

# HuggingFaceEmbeddings converts text into numbers that represent meaning
# This runs locally on your computer for free - no API key needed
from langchain_community.embeddings import HuggingFaceEmbeddings

# Chroma is a vector database - it stores embeddings and can search them fast
from langchain_community.vectorstores import Chroma

# RetrievalQA is the chain that connects the retriever to the AI model
from langchain.chains import RetrievalQA

# PromptTemplate lets us create a custom instruction for the AI
from langchain.prompts import PromptTemplate

# ChatGroq connects to the free Groq AI model (like ChatGPT but free)
from langchain_groq import ChatGroq


# SETTINGS - change these values to adjust how the system behaves
CHROMA_DB_DIR = "./chroma_db"     # folder where embeddings are saved on disk
CHUNK_SIZE = 500               # each chunk is 500 characters long
# chunks overlap by 50 chars so no info is lost at edges
CHUNK_OVERLAP = 50
GROQ_MODEL = "llama3-8b-8192"  # the free Groq AI model we are using


def load_and_split_pdf(pdf_path):
    # Load the PDF from the given file path
    # pages is a list where each item is one page of the PDF
    loader = PyPDFLoader(pdf_path)
    pages = loader.load()

    # Create a splitter that cuts text into chunks of 500 characters
    # chunk_overlap=50 means each chunk shares 50 characters with the next one
    # This prevents losing important info that falls right at the boundary
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    # Split all pages into chunks and return the list of chunks
    return splitter.split_documents(pages)


def _get_embeddings():
    # HuggingFace model that converts text into numbers
    # all-MiniLM-L6-v2 is a small, fast, free model
    # device=cpu means it runs on your normal computer processor, no GPU needed
    return HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"}
    )


def build_vectorstore(chunks, collection_name="pdf_docs"):
    # Clean the collection name because ChromaDB only allows letters, numbers, _ and -
    # re.sub replaces any other character with underscore _
    import re
    collection_name = re.sub(r'[^a-zA-Z0-9_-]', '_', collection_name)[:50]

    # Convert all chunks to embeddings and save them in ChromaDB
    # This does two things at once:
    # 1. Calls the embedding model on each chunk to get its numbers
    # 2. Saves those numbers in the ChromaDB database folder on disk
    vectorstore = Chroma.from_documents(
        documents=chunks,                # the text chunks from the PDF
        embedding=_get_embeddings(),     # the model that converts text to numbers
        persist_directory=CHROMA_DB_DIR,  # folder on disk to save the database
        collection_name=collection_name  # name for this group of embeddings
    )

    # Save the database to disk so we do not have to re-process next time
    vectorstore.persist()

    return vectorstore


def load_existing_vectorstore(collection_name="pdf_docs"):
    # Load a vectorstore that was already saved to disk
    # Used so we do not have to re-embed the PDF every time the app restarts
    return Chroma(
        persist_directory=CHROMA_DB_DIR,
        embedding_function=_get_embeddings(),
        collection_name=collection_name
    )


def build_qa_chain(vectorstore):
    # Create a retriever from the vectorstore
    # similarity search finds chunks with the most similar meaning to the question
    # k=4 means return the top 4 most relevant chunks
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4}
    )

    # Create a custom prompt that tells the AI what to do
    # context = the 4 relevant chunks retrieved from ChromaDB
    # question = what the user asked
    # The AI is told to ONLY use the context - not its own general knowledge
    prompt = PromptTemplate(
        template=(
            "Answer based ONLY on the context below. "
            "If the answer is not in the context, say I could not find that in the document.\n\n"
            "Context:\n{context}\n\n"
            "Question: {question}\n\n"
            "Answer:"
        ),
        input_variables=["context", "question"]
    )

    # Create the Groq AI model
    # temperature=0 means always give the same factual answer, no randomness
    llm = ChatGroq(model=GROQ_MODEL, temperature=0)

    # Build and return the full QA chain that ties everything together:
    # question goes in -> retriever finds chunks -> prompt is filled -> AI answers
    # return_source_documents=True means we also get back which chunks were used
    return RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",              # stuff all chunks into one prompt at once
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt}
    )


def answer_question(qa_chain, question):
    # Send the question through the full pipeline
    # This triggers: embed question -> search ChromaDB -> get chunks -> ask AI -> get answer
    result = qa_chain.invoke({"query": question})

    # Build the sources list - shows the user where each answer came from
    # page +1 because PDFs are numbered from 0 internally but humans count from 1
    # snippet is the first 150 characters of the chunk so the user can see the context
    sources = [
        {
            "page": d.metadata.get("page", 0) + 1,
            "snippet": d.page_content[:150].replace("\n", " ")
        }
        for d in result["source_documents"]
    ]

    # Return both the answer text and the source references
    return {
        "answer":  result["result"],
        "sources": sources
    }
