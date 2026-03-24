"""
Enterprise RAG System using Azure OpenAI and FAISS
Retrieval-Augmented Generation for enterprise policy queries
"""

import os
import logging
from typing import List, Tuple
import numpy as np
from dotenv import load_dotenv
from openai import AzureOpenAI
import faiss

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger(__name__)

# Azure OpenAI Configuration
AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_OPENAI_DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT")
AZURE_EMBEDDING_DEPLOYMENT = os.getenv("AZURE_EMBEDDING_DEPLOYMENT")
FAISS_INDEX_PATH = os.getenv("FAISS_INDEX_PATH", "./faiss_index.bin")

# Initialize Azure OpenAI Client
client = AzureOpenAI(
    api_key=AZURE_OPENAI_API_KEY,
    api_version="2024-02-15-preview",
    azure_endpoint=AZURE_OPENAI_ENDPOINT
)


class EnterpriseRAG:
    """
    Enterprise RAG system for policy queries using Azure OpenAI and FAISS
    """

    def __init__(self, data_file: str = "data.txt"):
        """
        Initialize the RAG system

        Args:
            data_file: Path to the enterprise data file
        """
        self.data_file = data_file
        self.documents: List[str] = []
        self.embeddings: np.ndarray = None
        self.index: faiss.IndexFlatL2 = None
        self.embedding_dim = 1536  # Ada embedding dimension for Azure OpenAI

        logger.info("Enterprise RAG system initialized")

    def load_data(self) -> List[str]:
        """
        Load enterprise policy data from file

        Returns:
            List of document chunks
        """
        try:
            with open(self.data_file, 'r', encoding='utf-8') as f:
                content = f.read()

            # Split content into sections/chunks
            chunks = self._chunk_text(content)
            self.documents = chunks

            logger.info(f"Loaded {len(chunks)} document chunks from {self.data_file}")
            return chunks

        except FileNotFoundError:
            logger.error(f"Data file not found: {self.data_file}")
            raise
        except Exception as e:
            logger.error(f"Error loading data: {str(e)}")
            raise

    def _chunk_text(self, text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
        """
        Split text into overlapping chunks

        Args:
            text: Text to chunk
            chunk_size: Size of each chunk in characters
            overlap: Overlap between chunks

        Returns:
            List of text chunks
        """
        chunks = []
        start = 0

        while start < len(text):
            end = start + chunk_size
            chunk = text[start:end]
            chunks.append(chunk.strip())
            start = end - overlap

        return [chunk for chunk in chunks if len(chunk) > 50]  # Filter small chunks

    def get_embedding(self, text: str) -> np.ndarray:
        """
        Get embedding for text using Azure OpenAI

        Args:
            text: Text to embed

        Returns:
            Embedding vector as numpy array
        """
        try:
            response = client.embeddings.create(
                input=text,
                model=AZURE_EMBEDDING_DEPLOYMENT
            )

            embedding = np.array(response.data[0].embedding, dtype=np.float32)
            return embedding

        except Exception as e:
            logger.error(f"Error getting embedding: {str(e)}")
            raise

    def build_faiss_index(self, force_rebuild: bool = False) -> faiss.IndexFlatL2:
        """
        Build FAISS index from document embeddings

        Args:
            force_rebuild: Force rebuild even if index exists

        Returns:
            FAISS index
        """
        # Try to load existing index
        if not force_rebuild and os.path.exists(FAISS_INDEX_PATH):
            try:
                self.index = faiss.read_index(FAISS_INDEX_PATH)
                logger.info(f"Loaded existing FAISS index from {FAISS_INDEX_PATH}")
                return self.index
            except Exception as e:
                logger.warning(f"Could not load existing index: {str(e)}")

        # Load documents if not already loaded
        if not self.documents:
            self.load_data()

        # Create FAISS index
        self.index = faiss.IndexFlatL2(self.embedding_dim)

        # Generate embeddings for all documents
        logger.info(f"Generating embeddings for {len(self.documents)} documents...")
        embeddings = []

        for i, doc in enumerate(self.documents):
            if i % 5 == 0:
                logger.info(f"Processing document {i+1}/{len(self.documents)}")

            embedding = self.get_embedding(doc)
            embeddings.append(embedding)

        # Convert to numpy array and add to index
        embeddings_array = np.array(embeddings, dtype=np.float32)
        self.embeddings = embeddings_array
        self.index.add(embeddings_array)

        # Save index
        faiss.write_index(self.index, FAISS_INDEX_PATH)
        logger.info(f"FAISS index saved to {FAISS_INDEX_PATH}")

        return self.index

    def search(self, query: str, k: int = 5) -> List[Tuple[str, float]]:
        """
        Search for relevant documents using the query

        Args:
            query: Search query
            k: Number of results to return

        Returns:
            List of (document, distance) tuples
        """
        if self.index is None:
            raise ValueError("FAISS index not built. Call build_faiss_index() first.")

        # Get query embedding
        query_embedding = self.get_embedding(query)
        query_embedding = np.array([query_embedding], dtype=np.float32)

        # Search index
        distances, indices = self.index.search(query_embedding, k)

        # Retrieve documents
        results = []
        for idx, distance in zip(indices[0], distances[0]):
            if idx < len(self.documents):
                results.append((self.documents[idx], float(distance)))

        logger.info(f"Found {len(results)} relevant documents for query: {query[:50]}...")
        return results

    def generate_answer(self, query: str, top_k: int = 3) -> str:
        """
        Generate answer using RAG pipeline (search + generation)

        Args:
            query: User query
            top_k: Number of context documents to use

        Returns:
            Generated answer
        """
        try:
            # Search for relevant documents
            search_results = self.search(query, k=top_k)

            if not search_results:
                return "No relevant information found in the enterprise database."

            # Build context from search results
            context = "\n---\n".join([doc for doc, _ in search_results])

            # Create prompt for GPT
            system_prompt = """You are an enterprise policy assistant. Answer questions about company policies
            based on the provided context. Be concise, accurate, and professional.
            If the information is not in the context, say so clearly."""

            user_message = f"""Based on the following enterprise policy information, please answer this question:

Question: {query}

Context:
{context}

Please provide a clear, concise answer based on the context provided."""

            # Generate answer using Azure OpenAI
            response = client.chat.completions.create(
                model=AZURE_OPENAI_DEPLOYMENT,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message}
                ],
                temperature=float(os.getenv("TEMPERATURE", 0.7)),
                max_tokens=int(os.getenv("MAX_TOKENS", 2000))
            )

            answer = response.choices[0].message.content
            logger.info(f"Generated answer for query: {query[:50]}...")

            return answer

        except Exception as e:
            logger.error(f"Error generating answer: {str(e)}")
            raise

    def get_answer_with_sources(self, query: str, top_k: int = 3) -> dict:
        """
        Generate answer with source information

        Args:
            query: User query
            top_k: Number of context documents to use

        Returns:
            Dictionary with answer and source documents
        """
        search_results = self.search(query, k=top_k)
        answer = self.generate_answer(query, top_k)

        return {
            "query": query,
            "answer": answer,
            "sources": [
                {"text": doc[:100] + "...", "relevance_score": float(distance)}
                for doc, distance in search_results
            ]
        }


# Global RAG instance
rag_system: EnterpriseRAG = None


def initialize_rag(data_file: str = "data.txt", rebuild_index: bool = False) -> EnterpriseRAG:
    """
    Initialize the RAG system (idempotent)

    Args:
        data_file: Path to data file
        rebuild_index: Force rebuild of FAISS index

    Returns:
        EnterpriseRAG instance
    """
    global rag_system

    if rag_system is None:
        rag_system = EnterpriseRAG(data_file)
        rag_system.build_faiss_index(force_rebuild=rebuild_index)

    return rag_system


def get_rag_system() -> EnterpriseRAG:
    """
    Get the global RAG system instance

    Returns:
        EnterpriseRAG instance
    """
    if rag_system is None:
        raise RuntimeError("RAG system not initialized. Call initialize_rag() first.")
    return rag_system