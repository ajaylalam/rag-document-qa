"""
app.py - The main UI file for the RAG Document Q&A System
This file creates the web page that the user sees in the browser.
Run this file with: python3.11 -m streamlit run app.py
"""

# ── IMPORTS ───────────────────────────────────────────────────────────────────
import os           # used to set environment variables like the API key
import streamlit as st  # streamlit is the tool that creates the web UI

# Import all the RAG functions we built in rag_pipeline.py
from rag_pipeline import (
    load_and_split_pdf,          # reads the PDF and splits it into small chunks
    build_vectorstore,           # converts chunks to embeddings and saves them
    load_existing_vectorstore,   # loads a previously saved vectorstore from disk
    build_qa_chain,              # connects the vectorstore to the AI model
    answer_question,             # takes a question and returns an answer
    CHROMA_DB_DIR                # the folder where embeddings are saved
)

# ── PAGE SETTINGS ─────────────────────────────────────────────────────────────
# This sets the browser tab title, icon, and layout of the page
st.set_page_config(
    page_title="RAG Document Q&A",   # text shown in the browser tab
    page_icon="📄",                   # emoji shown in the browser tab
    layout="centered"                 # centers the content on the page
)

# ── CUSTOM STYLING ─────────────────────────────────────────────────────────────
# This is CSS code that makes the page look nicer
# CSS is the language used to style websites (colors, borders, padding etc.)
st.markdown("""
<style>
    /* Makes the background of the main area light grey */
    .main { background-color: #f8f9fa; }

    /* Makes all buttons dark blue with white text */
    .stButton>button {
        background-color: #1a3c5e;
        color: white;
        border-radius: 8px;
        padding: 8px 20px;
        font-weight: bold;
    }

    /* Styles the answer box - light blue with a dark blue left border */
    .answer-box {
        background-color: #e8f4f8;
        border-left: 4px solid #1a3c5e;
        padding: 16px;
        border-radius: 4px;
        margin: 10px 0;
    }

    /* Styles the source reference boxes - grey with a smaller left border */
    .source-box {
        background-color: #f0f0f0;
        border-left: 3px solid #888;
        padding: 10px;
        border-radius: 4px;
        margin: 5px 0;
        font-size: 0.85em;
    }
</style>
""", unsafe_allow_html=True)


# ── SESSION STATE SETUP ───────────────────────────────────────────────────────
# Session state is like a memory for the app - it remembers values
# even when the user interacts with the page (because Streamlit re-runs
# the whole script on every interaction)

# qa_chain = the AI pipeline that answers questions (None until PDF is loaded)
if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = None

# pdf_loaded = True/False - tracks whether a PDF has been processed
if "pdf_loaded" not in st.session_state:
    st.session_state.pdf_loaded = False

# chat_history = a list of all questions and answers in this session
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# pdf_name = stores the name of the uploaded PDF file
if "pdf_name" not in st.session_state:
    st.session_state.pdf_name = ""


# ── PAGE HEADER ───────────────────────────────────────────────────────────────
# Shows the title and description at the top of the page
st.title(" RAG Document Q&A System")
st.markdown("Upload any PDF and ask questions about it in plain English. The AI finds the most relevant sections and answers with source references.")
st.divider()  # draws a horizontal line to separate the header from the content


# ── SIDEBAR (left panel) ──────────────────────────────────────────────────────
# Everything inside this block appears in the left sidebar
with st.sidebar:

    # ── API KEY SECTION ───────────────────────────────────────────────────────
    st.header("⚙️ Setup")

    # Creates a password input box for the Groq API key
    # type="password" means the text is hidden (shows dots instead)
    api_key = st.text_input(
        "Groq API Key",
        type="password",
        placeholder="gsk_...",
        help="Get your free key from console.groq.com"
    )

    # If the user has typed an API key, save it as an environment variable
    # Environment variables are like global settings that other parts of
    # the code can read - langchain_groq reads GROQ_API_KEY automatically
    if api_key:
        os.environ["GROQ_API_KEY"] = api_key

    st.divider()

    # ── PDF UPLOAD SECTION ────────────────────────────────────────────────────
    st.header(" Upload PDF")

    # Creates a file upload widget - only accepts PDF files
    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"],
        help="Upload any PDF — research paper, report, textbook, etc."
    )

    # Only show the Process button if BOTH a file is uploaded AND an API key is entered
    if uploaded_file and api_key:

        # Save the uploaded file temporarily on disk so PyPDFLoader can read it
        # (PyPDFLoader needs a file path, not the file content directly)
        temp_path = f"./temp_{uploaded_file.name}"

        # Show a "Process PDF" button - when clicked, run the full RAG pipeline
        if st.button(" Process PDF", use_container_width=True):

            # Show a spinner animation while processing
            with st.spinner("Reading and indexing your PDF... This may take 30-60 seconds."):
                try:
                    # Step 1: Write the uploaded file to disk as a temp file
                    with open(temp_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())

                    # Step 2: Load the PDF and split it into chunks
                    # Each chunk is ~500 characters of text
                    chunks = load_and_split_pdf(temp_path)

                    # Step 3: Convert chunks to embeddings and save in ChromaDB
                    # collection_name must be clean (no spaces/brackets) - 
                    # the build_vectorstore function handles this automatically
                    vectorstore = build_vectorstore(chunks, collection_name=uploaded_file.name)

                    # Step 4: Build the QA chain that connects ChromaDB to Groq AI
                    qa_chain = build_qa_chain(vectorstore)

                    # Step 5: Save everything to session state so the app remembers it
                    st.session_state.qa_chain    = qa_chain
                    st.session_state.pdf_loaded  = True
                    st.session_state.pdf_name    = uploaded_file.name
                    st.session_state.chat_history = []  # clear old chat when new PDF loaded

                    # Show a success message in the sidebar
                    st.success(f" '{uploaded_file.name}' processed! Ask your questions below.")

                except Exception as e:
                    # If anything goes wrong, show the error message in red
                    st.error(f"Error processing PDF: {str(e)}")

                finally:
                    # Always delete the temp file after processing, whether it worked or not
                    if os.path.exists(temp_path):
                        os.remove(temp_path)

    # If file uploaded but no API key, show a warning
    elif uploaded_file and not api_key:
        st.warning("⚠️ Please enter your Groq API key first.")

    # ── STATUS INDICATOR ──────────────────────────────────────────────────────
    st.divider()
    # Show green box if PDF is loaded, blue box if not
    if st.session_state.pdf_loaded:
        st.success(f" Loaded: {st.session_state.pdf_name}")
    else:
        st.info("No PDF loaded yet.")


# ── MAIN CONTENT AREA ─────────────────────────────────────────────────────────

# If no PDF is loaded yet, show the 3-step instruction cards
if not st.session_state.pdf_loaded:

    # Create 3 equal columns side by side
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("### 1️ Add API Key\nEnter your Groq API key in the sidebar.")
    with col2:
        st.markdown("### 2️ Upload PDF\nUpload any PDF file — any topic, any length.")
    with col3:
        st.markdown("### 3️ Ask Questions\nType any question and get answers with sources.")

else:
    # ── CHAT HISTORY DISPLAY ──────────────────────────────────────────────────
    # Loop through all previous questions and answers and display them
    for chat in st.session_state.chat_history:

        # Show the user's question in a user chat bubble
        with st.chat_message("user"):
            st.write(chat["question"])

        # Show the AI's answer in an assistant chat bubble
        with st.chat_message("assistant"):
            # Display the answer in the styled blue box
            st.markdown(
                f'<div class="answer-box">{chat["answer"]}</div>',
                unsafe_allow_html=True
            )

            # Show a collapsible section with the source document chunks
            # This is important - it shows WHERE in the PDF the answer came from
            if chat["sources"]:
                with st.expander(f"📚 View {len(chat['sources'])} source(s) from the document"):
                    for i, src in enumerate(chat["sources"]):
                        st.markdown(
                            f'<div class="source-box"><b>Source {i+1} — Page {src["page"]}</b><br>...{src["snippet"]}...</div>',
                            unsafe_allow_html=True
                        )

    # ── QUESTION INPUT BOX ────────────────────────────────────────────────────
    # This creates the chat input box at the bottom of the page
    # The user types their question here and presses Enter
    question = st.chat_input("Ask a question about your document...")

    # If the user has typed and submitted a question
    if question:

        # Show the question immediately in a user bubble
        with st.chat_message("user"):
            st.write(question)

        # Show the AI response in an assistant bubble
        with st.chat_message("assistant"):

            # Show a spinner while the AI is thinking
            with st.spinner("Searching document and generating answer..."):
                try:
                    # This is the core call - sends question through the RAG pipeline:
                    # question → embedding → ChromaDB search → top chunks → Groq AI → answer
                    result = answer_question(st.session_state.qa_chain, question)

                    # Display the answer in the styled blue box
                    st.markdown(
                        f'<div class="answer-box">{result["answer"]}</div>',
                        unsafe_allow_html=True
                    )

                    # Show source references so the user can verify the answer
                    if result["sources"]:
                        with st.expander(f"📚 View {len(result['sources'])} source(s) from the document"):
                            for i, src in enumerate(result["sources"]):
                                st.markdown(
                                    f'<div class="source-box"><b>Source {i+1} — Page {src["page"]}</b><br>...{src["snippet"]}...</div>',
                                    unsafe_allow_html=True
                                )

                    # Save this Q&A pair to chat history so it stays visible
                    st.session_state.chat_history.append({
                        "question": question,
                        "answer":   result["answer"],
                        "sources":  result["sources"]
                    })

                except Exception as e:
                    # If anything goes wrong, show the error in red
                    st.error(f"Error generating answer: {str(e)}")

    # ── CLEAR CHAT BUTTON ─────────────────────────────────────────────────────
    # Only show the clear button if there is chat history to clear
    if st.session_state.chat_history:
        if st.button("🗑️ Clear Chat History"):
            st.session_state.chat_history = []  # empty the chat history list
            st.rerun()                           # refresh the page to show empty chat