from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import os

load_dotenv()

def ingest_documents():
    """Ingest all txt documents from data folder into ChromaDB."""
    
    print("Loading all .txt documents from data folder...")
    
    # Load all .txt files from the data directory
    loader = DirectoryLoader(
        "data/",
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"}
    )
    documents = loader.load()
    
    print(f"Loaded {len(documents)} document(s)")
    
    # Split documents into chunks
    print("Splitting documents into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        length_function=len,
    )
    splits = text_splitter.split_documents(documents)
    
    print(f"Created {len(splits)} chunks")
    
    # Create embeddings using free HuggingFace model
    print("Creating embeddings using HuggingFace (this may take a moment on first run)...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'}
    )
    
    # Create and persist the vector store
    print("Persisting to ChromaDB...")
    vectorstore = Chroma.from_documents(
        documents=splits,
        embedding=embeddings,
        persist_directory="./chroma_db"
    )
    
    print(f"Ingestion Complete! Stored {len(splits)} chunks in ./chroma_db")

if __name__ == "__main__":
    ingest_documents()