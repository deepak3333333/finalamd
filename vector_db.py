import os
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb
from config import CHROMA_DB_DIR, EMBEDDINGS_MODEL_NAME
from utils.document_loaders import extract_text_from_file

# Set local cache directory for SentenceTransformers inside the workspace
os.environ["SENTENCE_TRANSFORMERS_HOME"] = str(CHROMA_DB_DIR / "hf_cache")

# Initialize SentenceTransformer
# Using a thread-safe singleton pattern
_embedding_model = None

def get_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        # Load local model
        _embedding_model = SentenceTransformer(EMBEDDINGS_MODEL_NAME)
    return _embedding_model

# Initialize ChromaDB Client
_chroma_client = None
_collection = None

def get_chroma_collection():
    global _chroma_client, _collection
    if _chroma_client is None:
        _chroma_client = chromadb.PersistentClient(path=str(CHROMA_DB_DIR))
        # Create or get the collection
        _collection = _chroma_client.get_or_create_collection(
            name="telecom_son_knowledge",
            metadata={"hnsw:space": "cosine"} # Use cosine similarity
        )
    return _collection

def add_document_to_vector_db(doc_id, filename, file_path, version):
    """
    Extracts, splits, embeds, and indexes a new document into ChromaDB.
    Maintains existing embeddings (does not overwrite).
    """
    # 1. Extract raw text from the file
    text = extract_text_from_file(file_path)
    if not text.strip():
        return 0
        
    # 2. Split text into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        length_function=len
    )
    chunks = text_splitter.split_text(text)
    if not chunks:
        return 0
        
    # 3. Embed chunks
    model = get_embedding_model()
    embeddings = model.encode(chunks, show_progress_bar=False).tolist()
    
    # 4. Ingest into ChromaDB
    collection = get_chroma_collection()
    
    ids = [f"doc_{doc_id}_v{version}_chunk_{i}" for i in range(len(chunks))]
    metadatas = [
        {
            "doc_id": doc_id,
            "filename": filename,
            "version": version,
            "chunk_index": i
        }
        for i in range(len(chunks))
    ]
    
    collection.add(
        ids=ids,
        embeddings=embeddings,
        metadatas=metadatas,
        documents=chunks
    )
    return len(chunks)

def query_vector_db(query, top_k=6, min_score=0.2):
    """
    Queries ChromaDB for semantically similar chunks.
    Returns list of dicts with text and metadata.
    """
    model = get_embedding_model()
    query_embedding = model.encode(query, show_progress_bar=False).tolist()
    
    collection = get_chroma_collection()
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )
    
    formatted_results = []
    if not results or not results['documents']:
        return formatted_results
        
    documents = results['documents'][0]
    metadatas = results['metadatas'][0]
    distances = results['distances'][0]
    ids = results['ids'][0]
    
    for i in range(len(documents)):
        # Calculate cosine similarity score from cosine distance
        # ChromaDB distance: 0 is identical, 2 is opposite (for cosine distance)
        # Cosine distance = 1 - cosine_similarity -> similarity = 1 - distance
        similarity = 1.0 - distances[i]
        
        # We can apply a mild similarity threshold filter if desired
        formatted_results.append({
            "id": ids[i],
            "text": documents[i],
            "metadata": metadatas[i],
            "score": float(similarity)
        })
        
    # Sort by score descending
    formatted_results.sort(key=lambda x: x['score'], reverse=True)
    return formatted_results
