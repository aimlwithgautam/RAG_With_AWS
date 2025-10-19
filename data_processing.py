from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_community.vectorstores import FAISS

def load_pdf_documents(data_directory="data"):
    """
    Load PDF documents from specified directory
    
    Args:
        data_directory (str): Path to directory containing PDF files
        
    Returns:
        list: List of loaded documents
    """
    loader = PyPDFDirectoryLoader(data_directory)
    documents = loader.load()
    return documents

def split_documents(documents, chunk_size=10000, chunk_overlap=1000):
    """
    Split documents into smaller chunks
    
    Args:
        documents (list): List of documents to split
        chunk_size (int): Size of each chunk
        chunk_overlap (int): Overlap between chunks
        
    Returns:
        list: List of document chunks
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    docs = text_splitter.split_documents(documents)
    return docs

def create_vector_store(docs, embeddings, index_name="faiss_index"):
    """
    Create and save FAISS vector store
    
    Args:
        docs (list): List of document chunks
        embeddings: Embedding model
        index_name (str): Name for the vector store index
    """
    vectorstore_faiss = FAISS.from_documents(docs, embeddings)
    vectorstore_faiss.save_local(index_name)
    return vectorstore_faiss

def load_vector_store(embeddings, index_name="faiss_index"):
    """
    Load existing FAISS vector store
    
    Args:
        embeddings: Embedding model
        index_name (str): Name of the vector store index
        
    Returns:
        FAISS: Loaded vector store
    """
    return FAISS.load_local(
        index_name,
        embeddings,
        allow_dangerous_deserialization=True
    )

def process_pdf_data(data_directory="data", embeddings=None):
    """
    Complete pipeline: Load PDFs, split, and create vector store
    
    Args:
        data_directory (str): Path to PDF directory
        embeddings: Embedding model
        
    Returns:
        bool: Success status
    """
    try:
        # Load documents
        documents = load_pdf_documents(data_directory)
        
        # Split documents
        docs = split_documents(documents)
        
        # Create vector store
        create_vector_store(docs, embeddings)
        
        return True
    except Exception as e:
        print(f"Error processing PDF data: {e}")
        return False