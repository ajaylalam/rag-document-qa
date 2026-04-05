# RAG Document Q&A System

This app lets you upload any PDF and ask questions about it in plain English.
The AI reads the document, finds the most relevant parts, and gives you an answer with the exact page it came from.

---

## What This Project Does

1. You upload a PDF (resume, textbook, research paper, anything)
2. The app breaks it into small pieces and converts each piece into numbers
3. Those numbers are saved in a database called ChromaDB
4. When you ask a question, it finds the pieces most similar to your question
5. It sends those pieces to a free AI (Groq) which reads them and gives you an answer
6. It also shows you which page of the PDF the answer came from

---

## How To Run This Project

### Step 1 - Make sure Python 3.11 is installed

Open your terminal and type:

    python3.11 --version

If you see a version number, you are good. If not, download Python 3.11 from python.org

---

### Step 2 - Open the project folder in terminal

    cd path/to/rag_project

---

### Step 3 - Install all required packages

    python3.11 -m pip install langchain==0.2.16 langchain-community==0.2.16 langchain-openai==0.1.23 chromadb==0.5.3 streamlit==1.37.0 pypdf==4.3.1 openai==1.40.0 sentence-transformers pillow langchain-groq

---

### Step 4 - Get a free Groq API key

1. Go to console.groq.com
2. Sign up for a free account (no credit card needed)
3. Click on API Keys
4. Click Create API Key
5. Copy the key (it starts with gsk\_)

---

### Step 5 - Run the app

    python3.11 -m streamlit run app.py

The app will open automatically in your browser at http://localhost:8501

---

### Step 6 - Use the app

1. Paste your Groq API key in the sidebar on the left
2. Click Browse Files and upload any PDF
3. Click Process PDF and wait about 30 seconds
4. Type any question in the chat box at the bottom
5. The AI will answer and show you which page it found the answer on

---

## How To Run With Docker (Optional)

Docker packages the whole app into a box so it runs the same on any computer.

Build the app:

    docker build -t rag-qa-app .

Run the app:

    docker run -p 8501:8501 rag-qa-app

Open your browser at http://localhost:8501

---

## Project Files Explained

    rag_project/
    |
    |-- app.py            The web interface - what the user sees in the browser
    |-- rag_pipeline.py   The brain - handles PDF reading, embeddings, and AI answers
    |-- requirements.txt  List of all Python packages needed to run this project
    |-- Dockerfile        Instructions to package the app into a Docker container
    |-- README.md         This file - explains how to run and understand the project

---

## Tech Stack (What Tools Are Used and Why)

| What it does             | Tool Used                      | Why we use it                                |
| ------------------------ | ------------------------------ | -------------------------------------------- |
| Read the PDF             | PyPDFLoader                    | Converts PDF pages into text                 |
| Split text into chunks   | RecursiveCharacterTextSplitter | Breaks long text into 500 character pieces   |
| Convert text to numbers  | HuggingFace all-MiniLM-L6-v2   | Free local model, no API needed              |
| Store and search numbers | ChromaDB                       | Fast database built for searching embeddings |
| Generate the answer      | Groq llama3-8b                 | Free and fast AI model                       |
| Connect everything       | LangChain RetrievalQA          | Ties retriever and AI together               |
| Web interface            | Streamlit                      | Turns Python code into a website             |
| Packaging                | Docker                         | Makes the app run the same anywhere          |

---

## Key Concepts Explained Simply

### RAG - Retrieval Augmented Generation

Normal AI tries to answer from memory. RAG is smarter - it first finds the relevant text from your document, then uses that text to answer. This means answers are accurate and come with proof.

### Embeddings

An embedding is a list of numbers that represents the meaning of a sentence. Sentences with similar meanings get similar numbers. This lets us search by meaning instead of just matching keywords.

Example: "dog" and "puppy" get similar numbers. "dog" and "airplane" get very different numbers.

### ChromaDB

A special type of database designed to store embeddings and find the most similar ones very quickly. When you ask a question, it finds the chunks whose numbers are closest to your question's numbers.

### Chunking

We split the PDF into 500 character pieces because AI models can only read a limited amount of text at once. We only send the relevant pieces, not the whole document.

### chunk_size=500

Each piece of text is 500 characters long. About 3 to 4 sentences.

### chunk_overlap=50

Each piece shares 50 characters with the next piece. This makes sure no important sentence gets cut in half and lost between two chunks.

### Temperature=0

This setting controls how creative the AI is. Temperature 0 means the AI always gives the same factual answer. Higher temperature means more creative but less accurate answers. For a Q&A system we always want 0.

---

## Troubleshooting

If you get "command not found: pip" - use pip3 instead

If you get "command not found: streamlit" - use python3.11 -m streamlit run app.py

If you get a Pillow error - run: brew install libjpeg then pip3 install pillow

If the app opens but gives an error - make sure your Groq API key is correctly pasted in the sidebar
