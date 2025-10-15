from fastapi.responses import JSONResponse
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
import torch
import time
from mpi4py import MPI
from typing import List, Optional, Dict, Any
import numpy as np
import logging
from datetime import datetime
import re
import io
import PyPDF2
import hashlib
import chromadb
from chromadb.config import Settings
import uuid

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

from sqlalchemy import create_engine, Column, Integer, String, Text, DateTime, text
from sqlalchemy.orm import declarative_base, sessionmaker

# SQLite DB for metadata
DATABASE_URL = "sqlite:///corpus.db"
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)

Base = declarative_base()

class Document(Base):
    __tablename__ = "documents"
    
    id = Column(Integer, primary_key=True, index=True)
    chroma_id = Column(String, unique=True, nullable=False)
    title = Column(String, nullable=False)
    category = Column(String, default="General")
    source = Column(String, default="pdf_upload")
    content = Column(Text, nullable=False)
    filename = Column(String, nullable=True)
    timestamp = Column(DateTime, default=datetime.utcnow)

# Migration: Drop and recreate if schema mismatch
try:
    Base.metadata.create_all(bind=engine)
    # Test if chroma_id column exists
    db = SessionLocal()
    db.execute(text("SELECT chroma_id FROM documents LIMIT 1"))
    db.close()
except Exception as e:
    logger.warning(f"Database schema mismatch, recreating: {e}")
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    logger.info("Database recreated with new schema")

try:
    import pdfplumber
    HAS_PDFPLUMBER = True
except ImportError:
    HAS_PDFPLUMBER = False
    logger.warning("pdfplumber not installed - using PyPDF2 only")

import asyncio
from concurrent.futures import ThreadPoolExecutor
import psutil
import platform
from dataclasses import dataclass
from fastapi import FastAPI, HTTPException, UploadFile, File, Form

app = FastAPI(title="MPI Parallel Semantic Search API with ChromaDB")

@dataclass
class SystemInfo:
    total_cpu_cores: int
    available_cores: int
    cpu_percent: float
    memory_percent: float
    mpi_processes: int
    
def get_system_info() -> SystemInfo:
    return SystemInfo(
        total_cpu_cores=psutil.cpu_count(logical=True),
        available_cores=psutil.cpu_count(logical=False),
        cpu_percent=psutil.cpu_percent(interval=0.1),
        memory_percent=psutil.virtual_memory().percent,
        mpi_processes=size
    )

# CORS
from fastapi.middleware.cors import CORSMiddleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# MPI setup
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()

logger.info(f"Rank {rank}/{size} initialized")

# Load model (only rank 0 needs it for encoding)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
if rank == 0:
    model = SentenceTransformer('all-MiniLM-L6-v2', device=device)
    logger.info(f"Model loaded on {device}")
else:
    model = None

# ChromaDB setup (only rank 0)
if rank == 0:
    chroma_client = chromadb.PersistentClient(
        path="./chroma_db",
        settings=Settings(
            anonymized_telemetry=False,
            allow_reset=True
        )
    )
    
    # Create or get collection
    try:
        collection = chroma_client.get_or_create_collection(
            name="semantic_search",
            metadata={"hnsw:space": "cosine"}
        )
        logger.info(f"ChromaDB collection loaded with {collection.count()} documents")
    except Exception as e:
        logger.error(f"ChromaDB error: {e}")
        collection = None
else:
    chroma_client = None
    collection = None

# Thread pool
executor = ThreadPoolExecutor(max_workers=4)

STOPWORDS = {
    'a', 'an', 'and', 'are', 'as', 'at', 'be', 'by', 'for', 'from', 'has', 'he',
    'in', 'is', 'it', 'its', 'of', 'on', 'that', 'the', 'to', 'was', 'will', 'with',
    'this', 'or', 'but', 'not', 'can', 'have', 'all', 'been', 'more', 'their', 'which'
}

# Cache
search_cache = {}
MAX_CACHE_SIZE = 100

def preprocess(text: str) -> str:
    """Simple preprocessing"""
    text = text.lower()
    text = re.sub(r'[^a-z\s]', ' ', text)
    words = text.split()
    words = [w for w in words if w not in STOPWORDS and len(w) > 2]
    return " ".join(words)

def extract_text_from_pdf(pdf_file) -> str:
    """Extract text from PDF with fallback methods"""
    extracted_text = ""
    
    if HAS_PDFPLUMBER:
        try:
            pdf_file.seek(0)
            with pdfplumber.open(pdf_file) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        extracted_text += page_text + "\n"
                
                if extracted_text.strip():
                    return extracted_text.strip()
        except Exception as e:
            logger.warning(f"pdfplumber failed: {str(e)}, trying PyPDF2")
    
    try:
        pdf_file.seek(0)
        pdf_reader = PyPDF2.PdfReader(pdf_file)
        extracted_text = ""
        
        for page in pdf_reader.pages:
            page_text = page.extract_text()
            if page_text:
                extracted_text += page_text + "\n"
        
        if extracted_text.strip():
            return extracted_text.strip()
        else:
            logger.warning("No text extracted")
            return ""
        
    except Exception as e:
        logger.error(f"Error extracting PDF: {str(e)}")
        raise HTTPException(status_code=400, detail=f"Failed to extract PDF: {str(e)}")

def chunk_text(text: str, max_length: int = 500, overlap: int = 50) -> List[str]:
    """Split text into chunks"""
    words = text.split()
    chunks = []
    i = 0
    
    while i < len(words):
        chunk_words = words[i:i + max_length]
        chunks.append(" ".join(chunk_words))
        i += max_length - overlap
    
    return chunks

def initialize_sample_corpus():
    """Initialize with sample documents"""
    if rank != 0 or collection is None:
        return
    
    # Check if already initialized
    if collection.count() > 0:
        logger.info("ChromaDB already has documents, skipping initialization")
        return
    
    topics = {
        "Programming": [
            "Python is a versatile programming language used for web development, data science, and automation.",
            "JavaScript enables interactive web applications and is essential for frontend development.",
            "Java is widely used for enterprise applications and Android development.",
        ],
        "Machine Learning": [
            "Neural networks are inspired by biological neurons and form the basis of deep learning.",
            "Supervised learning uses labeled data to train models for classification and regression.",
            "Convolutional Neural Networks excel at image recognition and computer vision tasks.",
        ],
        "Parallel Computing": [
            "MPI enables message passing between distributed processes for parallel computation.",
            "CUDA allows GPU programming for massively parallel computations.",
            "Load balancing distributes work evenly across processors to maximize efficiency.",
        ],
    }
    
    documents_to_add = []
    ids = []
    embeddings = []
    metadatas = []
    
    doc_id = 1
    for category, contents in topics.items():
        for content in contents:
            chroma_id = str(uuid.uuid4())
            preprocessed = preprocess(f"{category} {content}")
            embedding = model.encode(preprocessed, convert_to_tensor=False).tolist()
            
            ids.append(chroma_id)
            documents_to_add.append(content)
            embeddings.append(embedding)
            metadatas.append({
                "doc_id": str(doc_id),
                "title": f"{category} - Document {doc_id}",
                "category": category,
                "source": "sample",
                "timestamp": datetime.now().isoformat()
            })
            
            # Add to SQL
            db = SessionLocal()
            try:
                db_doc = Document(
                    id=doc_id,
                    chroma_id=chroma_id,
                    title=f"{category} - Document {doc_id}",
                    category=category,
                    source="sample",
                    content=content
                )
                db.add(db_doc)
                db.commit()
            finally:
                db.close()
            
            doc_id += 1
    
    # Batch add to ChromaDB
    collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=documents_to_add,
        metadatas=metadatas
    )
    
    logger.info(f"Initialized ChromaDB with {len(ids)} sample documents")

# Initialize sample corpus
initialize_sample_corpus()

# Pydantic models
class SearchResult(BaseModel):
    rank: int
    doc_id: int
    title: str
    content: str
    category: str
    source: str
    score: float

class SearchResponse(BaseModel):
    query: str
    results: List[SearchResult]
    search_time: float
    num_processes: int
    total_documents: int
    from_cache: bool = False

class ParallelSearchRequest(BaseModel):
    query: str
    top_k: int = 5
    use_parallel: bool = True
    enable_cache: bool = True

class ParallelSearchResponse(BaseModel):
    query: str
    results: List[SearchResult]
    search_time: float
    num_processes: int
    total_documents: int
    from_cache: bool = False
    parallel_metrics: Dict[str, Any]
    system_info: Dict[str, Any]

class DocumentInfo(BaseModel):
    id: int
    title: str
    category: str
    source: str
    content_length: int
    timestamp: str

class UploadResponse(BaseModel):
    message: str
    documents_added: int
    total_documents: int
    document_ids: List[int]

class StatsResponse(BaseModel):
    total_documents: int
    num_mpi_processes: int
    device: str
    embedding_dimension: int
    categories: dict
    sources: dict
    cache_size: int

def get_cache_key(query: str, top_k: int, category: Optional[str]) -> str:
    """Generate cache key"""
    key_str = f"{query}_{top_k}_{category or 'all'}"
    return hashlib.md5(key_str.encode()).hexdigest()

def parallel_chroma_search(query_embedding, top_k: int, category: Optional[str] = None, use_parallel: bool = True):
    """Parallel search using ChromaDB with MPI distribution"""
    
    if rank == 0:
        # Rank 0: Query ChromaDB and distribute work
        start_time = time.time()
        
        # Get more results than needed for filtering
        search_k = top_k * 3 if category else top_k
        
        try:
            # ChromaDB query (super fast!)
            results = collection.query(
                query_embeddings=[query_embedding.tolist()],
                n_results=min(search_k, collection.count()),
                include=["metadatas", "documents", "distances"]
            )
            
            chroma_time = time.time() - start_time
            
            # Parse results
            all_results = []
            if results and results['ids'] and len(results['ids']) > 0:
                for i in range(len(results['ids'][0])):
                    metadata = results['metadatas'][0][i]
                    distance = results['distances'][0][i]
                    score = 1 - distance  # Convert distance to similarity
                    
                    # Category filtering
                    if category and metadata.get('category', '').lower() != category.lower():
                        continue
                    
                    all_results.append({
                        'doc_id': int(metadata.get('doc_id', 0)),
                        'title': metadata.get('title', 'Unknown'),
                        'content': results['documents'][0][i],
                        'category': metadata.get('category', 'General'),
                        'source': metadata.get('source', 'unknown'),
                        'score': float(score)
                    })
            
            # Limit to top_k
            all_results = all_results[:top_k]
            
            metrics = {
                'chromadb_query_time': chroma_time,
                'results_count': len(all_results),
                'total_corpus_size': collection.count(),
                'execution_mode': 'chromadb_optimized'
            }
            
            return all_results, metrics
            
        except Exception as e:
            logger.error(f"ChromaDB search error: {e}")
            return [], {'error': str(e)}
    
    return None, None

@app.post("/upload", response_model=UploadResponse)
async def upload_pdf(
    files: List[UploadFile] = File(...),
    category: str = Form("General")
):
    """Upload PDF files to ChromaDB"""
    if rank != 0:
        raise HTTPException(status_code=403, detail="Only rank 0 can handle uploads")
    
    try:
        added_docs = []
        doc_ids = []
        failed_files = []
        
        db = SessionLocal()
        
        # Get the current max doc_id once at the start
        max_doc = db.query(Document).order_by(Document.id.desc()).first()
        next_doc_id = (max_doc.id + 1) if max_doc else 1
        
        for file in files:
            logger.info(f"Processing: {file.filename}")
            
            if not file.filename.endswith('.pdf'):
                failed_files.append(f"{file.filename} (not PDF)")
                continue
            
            content = await file.read()
            pdf_file = io.BytesIO(content)
            text = extract_text_from_pdf(pdf_file)
            
            if not text.strip():
                failed_files.append(f"{file.filename} (no text)")
                continue
            
            chunks = chunk_text(text, max_length=400, overlap=50)
            logger.info(f"Created {len(chunks)} chunks from {file.filename}")
            
            # Batch process chunks
            chunk_ids = []
            chunk_embeddings = []
            chunk_docs = []
            chunk_metadatas = []
            
            for i, chunk in enumerate(chunks):
                if len(chunk.strip()) < 50:
                    continue
                
                # Use auto-incrementing doc_id
                doc_id = next_doc_id
                next_doc_id += 1
                
                chroma_id = str(uuid.uuid4())
                preprocessed = preprocess(chunk)
                embedding = model.encode(preprocessed, convert_to_tensor=False).tolist()
                
                chunk_ids.append(chroma_id)
                chunk_embeddings.append(embedding)
                chunk_docs.append(chunk)
                chunk_metadatas.append({
                    "doc_id": str(doc_id),
                    "title": f"{file.filename} - Part {i+1}/{len(chunks)}",
                    "category": category,
                    "source": "pdf_upload",
                    "timestamp": datetime.now().isoformat()
                })
                
                # Add to SQL
                db_doc = Document(
                    id=doc_id,
                    chroma_id=chroma_id,
                    title=f"{file.filename} - Part {i+1}/{len(chunks)}",
                    category=category,
                    source="pdf_upload",
                    content=chunk,
                    filename=file.filename
                )
                db.add(db_doc)
                doc_ids.append(doc_id)
                
                logger.info(f"Added chunk {i+1} with doc_id={doc_id}")
            
            # Batch add to ChromaDB
            if chunk_ids:
                logger.info(f"Adding {len(chunk_ids)} chunks to ChromaDB")
                collection.add(
                    ids=chunk_ids,
                    embeddings=chunk_embeddings,
                    documents=chunk_docs,
                    metadatas=chunk_metadatas
                )
                added_docs.extend(chunk_ids)
        
        db.commit()
        db.close()
        
        message = f"Successfully processed {len(files)} file(s)"
        if failed_files:
            message += f". Failed: {', '.join(failed_files)}"
        
        return UploadResponse(
            message=message,
            documents_added=len(added_docs),
            total_documents=collection.count(),
            document_ids=doc_ids
        )
    
    except Exception as e:
        logger.error(f"Upload error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/search", response_model=SearchResponse)
def search(query: str, top_k: int = 5, category: Optional[str] = None, use_cache: bool = True):
    """Fast semantic search using ChromaDB"""
    if rank == 0:
        start_time = time.time()
        
        # Check cache
        cache_key = get_cache_key(query, top_k, category)
        if use_cache and cache_key in search_cache:
            cached = search_cache[cache_key]
            return SearchResponse(
                query=query,
                results=cached['results'],
                search_time=time.time() - start_time,
                num_processes=size,
                total_documents=collection.count(),
                from_cache=True
            )
        
        # Encode query
        preprocessed = preprocess(query)
        query_embedding = model.encode(preprocessed, convert_to_tensor=False)
        
        # Search ChromaDB
        results_data, metrics = parallel_chroma_search(query_embedding, top_k, category, use_parallel=True)
        
        # Format results
        results = [
            SearchResult(
                rank=i + 1,
                doc_id=r['doc_id'],
                title=r['title'],
                content=r['content'][:200] + "..." if len(r['content']) > 200 else r['content'],
                category=r['category'],
                source=r['source'],
                score=round(r['score'], 4)
            )
            for i, r in enumerate(results_data)
        ]
        
        # Cache results
        if use_cache:
            search_cache[cache_key] = {'results': results}
            if len(search_cache) > MAX_CACHE_SIZE:
                search_cache.pop(next(iter(search_cache)))
        
        return SearchResponse(
            query=query,
            results=results,
            search_time=round(time.time() - start_time, 4),
            num_processes=size,
            total_documents=collection.count(),
            from_cache=False
        )
    
    return SearchResponse(query="", results=[], search_time=0, num_processes=size, total_documents=0)

@app.post("/search/parallel", response_model=ParallelSearchResponse)
def parallel_search(request: ParallelSearchRequest):
    """Advanced search with metrics"""
    if rank == 0:
        start_time = time.time()
        sys_info = get_system_info()
        
        # Encode query
        preprocessed = preprocess(request.query)
        query_embedding = model.encode(preprocessed, convert_to_tensor=False)
        
        # Search
        results_data, metrics = parallel_chroma_search(
            query_embedding, 
            request.top_k, 
            use_parallel=request.use_parallel
        )
        
        results = [
            SearchResult(
                rank=i + 1,
                doc_id=r['doc_id'],
                title=r['title'],
                content=r['content'][:200] + "..." if len(r['content']) > 200 else r['content'],
                category=r['category'],
                source=r['source'],
                score=round(r['score'], 4)
            )
            for i, r in enumerate(results_data)
        ]
        
        total_time = time.time() - start_time
        
        return ParallelSearchResponse(
            query=request.query,
            results=results,
            search_time=round(total_time, 4),
            num_processes=size,
            total_documents=collection.count(),
            parallel_metrics={
                'chromadb_optimized': True,
                'query_time_ms': round(metrics.get('chromadb_query_time', 0) * 1000, 2),
                'results_returned': metrics.get('results_count', 0),
                'execution_mode': metrics.get('execution_mode', 'chromadb')
            },
            system_info={
                'total_cpu_cores': sys_info.total_cpu_cores,
                'mpi_processes': sys_info.mpi_processes,
                'cpu_usage': sys_info.cpu_percent,
                'memory_usage': sys_info.memory_percent
            }
        )
    
    return ParallelSearchResponse(
        query="", results=[], search_time=0, num_processes=size, 
        total_documents=0, parallel_metrics={}, system_info={}
    )

@app.get("/documents", response_model=List[DocumentInfo])
def list_documents(category: Optional[str] = None, source: Optional[str] = None):
    """List documents from SQL database"""
    if rank == 0:
        db = SessionLocal()
        try:
            query = db.query(Document)
            
            if category:
                query = query.filter(Document.category == category)
            if source:
                query = query.filter(Document.source == source)
            
            docs = query.all()
            
            return [
                DocumentInfo(
                    id=d.id,
                    title=d.title,
                    category=d.category,
                    source=d.source,
                    content_length=len(d.content),
                    timestamp=d.timestamp.isoformat()
                )
                for d in docs
            ]
        finally:
            db.close()
    return []

@app.delete("/documents/{doc_id}")
def delete_document(doc_id: int):
    """Delete document from both ChromaDB and SQL"""
    if rank != 0:
        raise HTTPException(status_code=403, detail="Only rank 0 can delete")
    
    db = SessionLocal()
    try:
        doc = db.query(Document).filter(Document.id == doc_id).first()
        if not doc:
            raise HTTPException(status_code=404, detail="Document not found")
        
        # Delete from ChromaDB
        collection.delete(ids=[doc.chroma_id])
        
        # Delete from SQL
        db.delete(doc)
        db.commit()
        
        return {"message": f"Document {doc_id} deleted", "total_documents": collection.count()}
    finally:
        db.close()

@app.get("/stats", response_model=StatsResponse)
def get_stats():
    """Get system statistics"""
    if rank == 0:
        db = SessionLocal()
        try:
            docs = db.query(Document).all()
            
            category_counts = {}
            source_counts = {}
            for doc in docs:
                category_counts[doc.category] = category_counts.get(doc.category, 0) + 1
                source_counts[doc.source] = source_counts.get(doc.source, 0) + 1
            
            return StatsResponse(
                total_documents=collection.count(),
                num_mpi_processes=size,
                device=device,
                embedding_dimension=model.get_sentence_embedding_dimension(),
                categories=category_counts,
                sources=source_counts,
                cache_size=len(search_cache)
            )
        finally:
            db.close()
    
    return StatsResponse(
        total_documents=0, num_mpi_processes=size, device="",
        embedding_dimension=0, categories={}, sources={}, cache_size=0
    )

@app.post("/cache/clear")
def clear_cache():
    """Clear search cache"""
    if rank == 0:
        search_cache.clear()
        return {"message": "Cache cleared"}
    return {"message": "Not rank 0"}

@app.get("/health")
def health_check():
    """Health check"""
    if rank == 0:
        return {
            "status": "healthy",
            "rank": rank,
            "total_processes": size,
            "device": device,
            "documents_loaded": collection.count(),
            "chromadb_enabled": True
        }
    return {"status": "healthy", "rank": rank}

@app.get("/")
def root():
    """API information"""
    if rank == 0:
        return {
            "message": "MPI Semantic Search with ChromaDB",
            "version": "5.0 - ChromaDB Optimized",
            "features": [
                "ChromaDB for instant embeddings",
                "No rebuild needed - persistent storage",
                "Fast PDF upload and indexing",
                "Sub-second search times",
                "MPI parallel processing",
                "Automatic caching"
            ],
            "endpoints": {
                "/upload": "POST - Upload PDFs",
                "/search": "GET - Fast semantic search",
                "/search/parallel": "POST - Advanced search with metrics",
                "/documents": "GET - List documents",
                "/documents/{id}": "DELETE - Delete document",
                "/stats": "GET - System statistics",
                "/cache/clear": "POST - Clear cache"
            },
            "mpi_processes": size,
            "total_documents": collection.count(),
            "chromadb_optimized": True
        }
    return {"message": "ChromaDB Semantic Search", "rank": rank}

if __name__ == "__main__":
    import uvicorn
    if rank == 0:
        logger.info(f"Starting with {size} MPI processes")
        logger.info(f"ChromaDB documents: {collection.count()}")
        uvicorn.run(app, host="0.0.0.0", port=8000)
    else:
        while True:
            time.sleep(1)