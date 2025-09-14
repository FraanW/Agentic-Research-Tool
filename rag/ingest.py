# rag/ingest.py

import os
import base64
import requests
from typing import List
from fastapi import UploadFile
import pypdf
import docx  # <-- Import docx
from pptx import Presentation  # <-- Import pptx
import io
import chromadb
from langchain_community.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from core.config import settings

CHROMA_DB_PATH = "./chroma_db"
EMBEDDING_MODEL = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
os.makedirs(CHROMA_DB_PATH, exist_ok=True)
client = chromadb.PersistentClient(path=CHROMA_DB_PATH)

def process_pdf(file_content: bytes) -> str:
    text = ""
    with io.BytesIO(file_content) as pdf_file:
        reader = pypdf.PdfReader(pdf_file)
        for page in reader.pages:
            text += page.extract_text() or ""
    return text

# ✅ NEW: Function to process .docx files
def process_docx(file_content: bytes) -> str:
    text = ""
    with io.BytesIO(file_content) as doc_file:
        doc = docx.Document(doc_file)
        for para in doc.paragraphs:
            text += para.text + "\n"
    return text

# ✅ NEW: Function to process .pptx files
def process_pptx(file_content: bytes) -> str:
    text = ""
    with io.BytesIO(file_content) as ppt_file:
        prs = Presentation(ppt_file)
        for slide in prs.slides:
            for shape in slide.shapes:
                if hasattr(shape, "text"):
                    text += shape.text + "\n"
    return text

def process_image_with_openrouter(file_content: bytes) -> str:
    base64_image = base64.b64encode(file_content).decode('utf-8')
    headers = {
        "Authorization": f"Bearer {settings.OPENROUTER_API_KEY}",
        "Content-Type": "application/json"
    }
    data = { "model": "sonoma-dusk/sonoma-dusk-alpha", "messages": [ { "role": "user", "content": [ { "type": "text", "text": "Transcribe all text from this image accurately. Only return the transcribed text." }, { "type": "image_url", "image_url": { "url": f"data:image/jpeg;base64,{base64_image}" } } ] } ] }
    try:
        response = requests.post("https://openrouter.ai/api/v1/chat/completions", headers=headers, json=data)
        response.raise_for_status()
        content = response.json()['choices'][0]['message']['content']
        return content
    except requests.exceptions.RequestException as e:
        print(f"Error calling OpenRouter OCR: {e}")
        return f"Error performing OCR: {e}"

async def ingest_files(files: List[UploadFile], research_id: str):
    """Ingests files into a research-specific ChromaDB collection."""
    texts = []
    for file in files:
        content = await file.read()
        filename = file.filename.lower()
        
        # ✅ UPDATED: Added logic for new file types
        if filename.endswith(".pdf"):
            texts.append(process_pdf(content))
        elif filename.endswith(".docx"):
            texts.append(process_docx(content))
        elif filename.endswith(".pptx"):
            texts.append(process_pptx(content))
        elif filename.endswith(".txt"):
            texts.append(content.decode('utf-8'))
        elif filename.endswith((".png", ".jpg", ".jpeg")):
            texts.append(process_image_with_openrouter(content))

    if not texts:
        return

    docs = text_splitter.create_documents(texts)
    
    vector_store = Chroma(
        client=client,
        collection_name=research_id,
        embedding_function=EMBEDDING_MODEL,
    )
    vector_store.add_documents(docs)
    print(f"✅ Ingested {len(files)} files into collection: {research_id}")

def get_retriever(research_id: str):
    """Returns a retriever for a specific research project's collection."""
    vector_store = Chroma(
        client=client,
        collection_name=research_id,
        embedding_function=EMBEDDING_MODEL,
    )
    return vector_store.as_retriever(search_kwargs={"k": 5})