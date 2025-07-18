import os
import shutil
import logging
from threading import Lock
from datetime import date

import nest_asyncio
from flask import Flask, render_template, request, jsonify
from PyPDF2 import PdfReader
from dotenv import load_dotenv
from werkzeug.utils import secure_filename
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import Chroma
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain.prompts import PromptTemplate

# Apply nest_asyncio to allow asyncio in environments like Flask
nest_asyncio.apply()

# --- Initial Setup ---
load_dotenv()
app = Flask(__name__)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --- Constants and Configuration ---
UPLOAD_FOLDER = "./uploads"
VECTOR_DB_BASE_DIR = "./chroma_dbs"
ALLOWED_EXTENSIONS = {'pdf'}
DAILY_UPLOAD_LIMIT = 2

# --- Create required directories ---
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(VECTOR_DB_BASE_DIR, exist_ok=True)

# --- Global State Management ---
global_lock = Lock()
global_chains = {}
user_upload_counts = {}

def cleanup_previous_session():
    """Remove all files from the previous session for a clean start."""
    logger.info("Cleaning up old files for a fresh session.")
    folders_to_clean = [UPLOAD_FOLDER, VECTOR_DB_BASE_DIR]
    for folder in folders_to_clean:
        for item_name in os.listdir(folder):
            item_path = os.path.join(folder, item_name)
            try:
                if os.path.isfile(item_path) or os.path.islink(item_path):
                    os.unlink(item_path)
                elif os.path.isdir(item_path):
                    shutil.rmtree(item_path)
            except Exception as e:
                logger.error(f'Could not delete {item_path}. Reason: {e}')
    logger.info("Cleanup complete. Ready to start.")

def allowed_file(filename):
    """Check if the uploaded file has a .pdf extension."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def get_safe_db_path(filename):
    """Generate a secure path for the Chroma DB based on the filename."""
    safe_name = secure_filename(filename)
    return os.path.join(VECTOR_DB_BASE_DIR, f"db_{safe_name}")

def get_pdf_text(pdf_path):
    """Extract all text from a given PDF file."""
    text = ""
    try:
        with open(pdf_path, 'rb') as f:
            pdf_reader = PdfReader(f)
            for page in pdf_reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text
    except Exception as e:
        logger.error(f"Failed to read text from {pdf_path}: {e}")
    return text

def create_vectorstore(pdf_path, db_path, original_filename):
    """Create and persist a Chroma vector store from PDF text."""
    raw_text = get_pdf_text(pdf_path)
    if not raw_text.strip():
        logger.warning(f"PDF '{original_filename}' appears to be empty or could not be read.")
        return None

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = text_splitter.split_text(raw_text)
    if not chunks:
        logger.warning(f"Could not split text into chunks for '{original_filename}'.")
        return None

    try:
        embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
        vectorstore = Chroma.from_texts(texts=chunks, embedding=embeddings, persist_directory=db_path)
        vectorstore.persist()
        return vectorstore
    except Exception as e:
        logger.error(f"Vector store creation failed for '{original_filename}': {e}", exc_info=True)
        if os.path.exists(db_path):
            shutil.rmtree(db_path)  # Clean up failed attempt
        return None

def create_conversation_chain(vectorstore):
    """Create a conversational retrieval chain with a custom prompt."""
    custom_prompt_template = """
    You are an assistant for question-answering tasks for a specific document.
    Use ONLY the following pieces of retrieved context to answer the question.
    If the question is a general greeting, a salutation (like "hello", "hi"), or is otherwise not relevant to the context,
    politely state that you can only answer questions about the document's content.
    If you don't know the answer from the context provided, just say that you cannot find the answer in the document.
    Do not use your own knowledge and do not make up an answer.

    Context:
    {context}

    Question: {question}

    Helpful Answer:"""

    QA_PROMPT = PromptTemplate(
        template=custom_prompt_template, input_variables=["context", "question"]
    )

    try:
        llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", temperature=0.3, convert_system_message_to_human=True)
        memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True, output_key='answer')
        
        chain = ConversationalRetrievalChain.from_llm(
            llm=llm,
            retriever=vectorstore.as_retriever(),
            memory=memory,
            return_source_documents=True,
            combine_docs_chain_kwargs={"prompt": QA_PROMPT}
        )
        return chain
    except Exception as e:
        logger.error(f"Failed to create conversation chain: {e}")
        return None

def process_and_load_pdf(filename):
    """Orchestrate the processing of a PDF file into a usable chat chain."""
    with global_lock:
        if filename in global_chains:
            logger.info(f"'{filename}' is already loaded. No action needed.")
            return True

    pdf_path = os.path.join(UPLOAD_FOLDER, filename)
    db_path = get_safe_db_path(filename)
    
    vectorstore = create_vectorstore(pdf_path, db_path, original_filename=filename)

    if vectorstore:
        chain = create_conversation_chain(vectorstore)
        if chain:
            with global_lock:
                global_chains[filename] = chain
            return True
    return False

# --- Flask Routes ---

@app.route('/')
def index():
    """Serve the main HTML page."""
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    """Handle PDF file uploads, rate limiting, and processing."""
    user_ip = request.headers.get('X-Forwarded-For', request.remote_addr)
    today_str = date.today().isoformat()

    with global_lock:
        if user_ip in user_upload_counts and user_upload_counts[user_ip]['date'] == today_str:
            if user_upload_counts[user_ip]['count'] >= DAILY_UPLOAD_LIMIT:
                msg = f"You have reached your daily upload limit of {DAILY_UPLOAD_LIMIT}. Please try again tomorrow."
                logger.warning(f"Rate limit hit for IP: {user_ip}")
                return jsonify({"success": False, "message": msg}), 429
        else:
            user_upload_counts[user_ip] = {'date': today_str, 'count': 0}

    if 'pdf_file' not in request.files:
        return jsonify({"success": False, "message": "No file part in the request."}), 400
    file = request.files['pdf_file']
    if file.filename == '':
        return jsonify({"success": False, "message": "No file selected."}), 400

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        upload_path = os.path.join(UPLOAD_FOLDER, filename)
        
        if os.path.exists(upload_path):
            return jsonify({"success": False, "message": f"A file named '{filename}' already exists."}), 409

        file.save(upload_path)
        
        if process_and_load_pdf(filename):
            with global_lock:
                user_upload_counts[user_ip]['count'] += 1
            logger.info(f"Upload successful for '{filename}' from {user_ip}. Daily count: {user_upload_counts[user_ip]['count']}.")
            return jsonify({"success": True, "filename": filename, "message": f"'{filename}' is ready to chat."}), 201
        else:
            os.remove(upload_path)
            return jsonify({"success": False, "message": f"Could not process '{filename}'. The file might be empty or corrupted."}), 500

    return jsonify({"success": False, "message": "Invalid file type. Only PDFs are allowed."}), 400

@app.route('/chat', methods=['POST'])
def chat():
    """Handle chat requests for a specific PDF."""
    data = request.json
    filename = data.get('filename')
    question = data.get('question')

    if not filename or not question:
        return jsonify({"success": False, "message": "Request must include a filename and a question."}), 400

    with global_lock:
        chain = global_chains.get(filename)

    if not chain:
        return jsonify({"success": False, "message": f"The chat for '{filename}' is not available or does not exist."}), 404

    try:
        result = chain({"question": question})
        source_docs = [{"page_content": doc.page_content, "metadata": doc.metadata or {}} for doc in result.get('source_documents', [])]
        return jsonify({"success": True, "answer": result.get('answer'), "source_documents": source_docs}), 200
    except Exception as e:
        logger.error(f"An error occurred during chat for '{filename}': {e}", exc_info=True)
        return jsonify({"success": False, "message": "An internal error occurred during the chat."}), 500

@app.route('/pdfs', methods=['GET'])
def list_pdfs():
    """Return a list of all currently loaded PDF filenames."""
    with global_lock:
        available_pdfs = sorted(list(global_chains.keys()))
    return jsonify({"success": True, "pdfs": available_pdfs}), 200

@app.route('/delete/<path:filename>', methods=['DELETE'])
def delete_pdf(filename):
    """Delete a PDF, its vector store, and its chat chain."""
    # Sanitize the incoming filename to match the key used internally.
    key_to_delete = secure_filename(filename)
    
    upload_path = os.path.join(UPLOAD_FOLDER, key_to_delete)
    db_path = get_safe_db_path(key_to_delete)

    with global_lock:
        # Use the sanitized key to find and remove the item.
        if key_to_delete not in global_chains:
            logger.warning(f"Delete attempt failed. Original name: '{filename}', Sanitized key: '{key_to_delete}' not found.")
            return jsonify({"success": False, "message": f"'{filename}' not found."}), 404
        
        global_chains.pop(key_to_delete, None)
    
    try:
        if os.path.exists(upload_path):
            os.remove(upload_path)
        if os.path.exists(db_path):
            shutil.rmtree(db_path)
        logger.info(f"Successfully deleted '{key_to_delete}'.")
        return jsonify({"success": True, "message": f"'{filename}' has been deleted."}), 200
    except Exception as e:
        logger.error(f"File deletion failed for '{key_to_delete}': {e}")
        return jsonify({"success": False, "message": "An error occurred while deleting the files."}), 500

if __name__ == '__main__':
    cleanup_previous_session()
    app.run(host='0.0.0.0', port=5000, debug=True)