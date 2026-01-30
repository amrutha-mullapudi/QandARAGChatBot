"""
Embedding Module
Generates embeddings using HuggingFace sentence-transformers
"""
import logging
from typing import List, Dict
import numpy as np
from sentence_transformers import SentenceTransformer
from config.settings import EMBEDDING_MODEL, EMBEDDING_DIMENSION

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class EmbeddingGenerator:
    """
    Generates embeddings for text using HuggingFace models
    """
    
    _model = None  # Singleton pattern to avoid reloading model
    
    @classmethod
    def get_model(cls):
        """
        Get or initialize the embedding model (singleton)
        
        Returns:
            SentenceTransformer model
        """
        if cls._model is None:
            logger.info(f"Loading embedding model: {EMBEDDING_MODEL}")
            cls._model = SentenceTransformer(EMBEDDING_MODEL)
            logger.info(f"✓ Model loaded. Embedding dimension: {cls._model.get_sentence_embedding_dimension()}")
        
        return cls._model
    
    @classmethod
    def generate_embedding(cls, text: str) -> List[float]:
        """
        Generate embedding for a single text
        
        Args:
            text: Input text
            
        Returns:
            Embedding vector as list of floats
        """
        model = cls.get_model()
        
        # Clean text
        text = text.replace("\n", " ").strip()
        
        # Generate embedding
        embedding = model.encode(text, convert_to_tensor=False)
        
        return embedding.tolist()
    
    @classmethod
    def generate_embeddings_batch(cls, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        """
        Generate embeddings for multiple texts efficiently
        
        Args:
            texts: List of texts
            batch_size: Batch size for processing
            
        Returns:
            List of embedding vectors
        """
        model = cls.get_model()
        
        # Clean texts
        texts = [text.replace("\n", " ").strip() for text in texts]
        
        logger.info(f"Generating embeddings for {len(texts)} texts...")
        
        # Generate embeddings with progress
        embeddings = model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_tensor=False
        )
        
        logger.info(f"✓ Generated {len(embeddings)} embeddings")
        
        return embeddings.tolist()
    
    @classmethod
    def embed_chunks(cls, chunks: List[Dict]) -> List[Dict]:
        """
        Add embeddings to chunks
        
        Args:
            chunks: List of chunk dictionaries
            
        Returns:
            Chunks with embeddings added
        """
        # Extract texts
        texts = [chunk["text"] for chunk in chunks]
        
        # Generate embeddings
        embeddings = cls.generate_embeddings_batch(texts)
        
        # Add embeddings to chunks
        for chunk, embedding in zip(chunks, embeddings):
            chunk["embedding"] = embedding
        
        logger.info(f"✓ Added embeddings to {len(chunks)} chunks")
        
        return chunks
    
    @staticmethod
    def cosine_similarity(vec1: List[float], vec2: List[float]) -> float:
        """
        Calculate cosine similarity between two vectors
        
        Args:
            vec1: First vector
            vec2: Second vector
            
        Returns:
            Similarity score between -1 and 1
        """
        vec1 = np.array(vec1)
        vec2 = np.array(vec2)
        
        # Cosine similarity
        similarity = np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))
        
        return float(similarity)
    
    @staticmethod
    def euclidean_distance(vec1: List[float], vec2: List[float]) -> float:
        """
        Calculate Euclidean distance between two vectors
        
        Args:
            vec1: First vector
            vec2: Second vector
            
        Returns:
            Distance
        """
        vec1 = np.array(vec1)
        vec2 = np.array(vec2)
        
        distance = np.linalg.norm(vec1 - vec2)
        
        return float(distance)


def generate_embedding(text: str) -> List[float]:
    """
    Convenience function to generate single embedding
    """
    return EmbeddingGenerator.generate_embedding(text)


def generate_embeddings(texts: List[str]) -> List[List[float]]:
    """
    Convenience function to generate multiple embeddings
    """
    return EmbeddingGenerator.generate_embeddings_batch(texts)


def embed_chunks(chunks: List[Dict]) -> List[Dict]:
    """
    Convenience function to embed chunks
    """
    return EmbeddingGenerator.embed_chunks(chunks)
