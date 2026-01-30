"""
Text Chunking Module
Splits text into appropriately sized chunks with metadata
"""
import logging
from typing import List, Dict, Tuple
import re

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TextChunker:
    """
    Splits text into chunks with overlap for semantic coherence
    """
    
    @staticmethod
    def count_words(text: str) -> int:
        """Count words in text (rough approximation)"""
        return len(text.split())
    
    @staticmethod
    def estimate_tokens(text: str) -> int:
        """
        Estimate token count (rough: 1 token ≈ 4 characters)
        For accurate count, use tiktoken library
        """
        return len(text) // 4
    
    @staticmethod
    def chunk_by_characters(
        text: str,
        chunk_size: int = 512,
        overlap: int = 50,
        source_url: str = "",
        source_id: str = ""
    ) -> List[Dict]:
        """
        Split text into fixed-size character chunks with overlap
        
        Args:
            text: Input text
            chunk_size: Characters per chunk
            overlap: Overlap characters between chunks
            source_url: Source URL for metadata
            source_id: Source document ID
            
        Returns:
            List of chunk dictionaries with metadata
        """
        chunks = []
        start = 0
        chunk_id = 0
        
        while start < len(text):
            end = min(start + chunk_size, len(text))
            chunk_text = text[start:end]
            
            if chunk_text.strip():  # Only add non-empty chunks
                chunks.append({
                    "id": f"{source_id}_chunk_{chunk_id}",
                    "text": chunk_text,
                    "start_char": start,
                    "end_char": end,
                    "source_url": source_url,
                    "source_id": source_id,
                    "chunk_index": chunk_id,
                    "size": len(chunk_text),
                    "estimated_tokens": TextChunker.estimate_tokens(chunk_text),
                    "method": "character"
                })
                chunk_id += 1
            
            # Move start position with overlap
            start = end - overlap if overlap > 0 else end
        
        return chunks
    
    @staticmethod
    def chunk_by_sentences(
        text: str,
        sentences_per_chunk: int = 3,
        source_url: str = "",
        source_id: str = ""
    ) -> List[Dict]:
        """
        Split text into chunks based on sentences
        More semantic than character-based
        
        Args:
            text: Input text
            sentences_per_chunk: Number of sentences per chunk
            source_url: Source URL for metadata
            source_id: Source document ID
            
        Returns:
            List of chunk dictionaries with metadata
        """
        # Simple sentence splitter using regex
        # Split on . ! ? followed by space and capital letter or end of text
        sentence_pattern = r'(?<=[.!?])\s+(?=[A-Z])|(?<=[.!?])$'
        sentences = re.split(sentence_pattern, text)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        chunks = []
        chunk_id = 0
        
        for i in range(0, len(sentences), sentences_per_chunk):
            sentence_group = sentences[i:i + sentences_per_chunk]
            chunk_text = ' '.join(sentence_group)
            
            if chunk_text.strip():
                chunks.append({
                    "id": f"{source_id}_chunk_{chunk_id}",
                    "text": chunk_text,
                    "sentence_count": len(sentence_group),
                    "source_url": source_url,
                    "source_id": source_id,
                    "chunk_index": chunk_id,
                    "size": len(chunk_text),
                    "estimated_tokens": TextChunker.estimate_tokens(chunk_text),
                    "method": "sentence"
                })
                chunk_id += 1
        
        return chunks
    
    @staticmethod
    def chunk_by_paragraphs(
        text: str,
        source_url: str = "",
        source_id: str = "",
        min_paragraph_size: int = 50
    ) -> List[Dict]:
        """
        Split text into chunks based on paragraphs
        Preserves semantic boundaries
        
        Args:
            text: Input text
            source_url: Source URL for metadata
            source_id: Source document ID
            min_paragraph_size: Minimum paragraph size to keep
            
        Returns:
            List of chunk dictionaries with metadata
        """
        paragraphs = text.split('\n\n')
        paragraphs = [p.strip() for p in paragraphs if len(p.strip()) >= min_paragraph_size]
        
        chunks = []
        chunk_id = 0
        
        for para in paragraphs:
            if para.strip():
                chunks.append({
                    "id": f"{source_id}_chunk_{chunk_id}",
                    "text": para,
                    "source_url": source_url,
                    "source_id": source_id,
                    "chunk_index": chunk_id,
                    "size": len(para),
                    "estimated_tokens": TextChunker.estimate_tokens(para),
                    "method": "paragraph"
                })
                chunk_id += 1
        
        return chunks
    
    @staticmethod
    def chunk_by_semantic_boundaries(
        text: str,
        chunk_size: int = 512,
        overlap: int = 50,
        source_url: str = "",
        source_id: str = ""
    ) -> List[Dict]:
        """
        Smart chunking that respects semantic boundaries
        Tries to split on paragraphs first, then sentences, then characters
        
        Args:
            text: Input text
            chunk_size: Target characters per chunk
            overlap: Overlap characters between chunks
            source_url: Source URL for metadata
            source_id: Source document ID
            
        Returns:
            List of chunk dictionaries with metadata
        """
        chunks = []
        current_chunk = ""
        chunk_id = 0
        paragraphs = text.split('\n\n')
        
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            
            # If adding this paragraph exceeds chunk size, save current chunk
            if len(current_chunk) + len(para) > chunk_size and current_chunk.strip():
                # Split current chunk if too large
                if len(current_chunk) > chunk_size:
                    # Further split by sentences
                    sub_chunks = TextChunker.chunk_by_sentences(
                        current_chunk,
                        sentences_per_chunk=3,
                        source_url=source_url,
                        source_id=source_id
                    )
                    for sub_chunk in sub_chunks:
                        sub_chunk["id"] = f"{source_id}_chunk_{chunk_id}"
                        sub_chunk["chunk_index"] = chunk_id
                        chunks.append(sub_chunk)
                        chunk_id += 1
                else:
                    chunks.append({
                        "id": f"{source_id}_chunk_{chunk_id}",
                        "text": current_chunk.strip(),
                        "source_url": source_url,
                        "source_id": source_id,
                        "chunk_index": chunk_id,
                        "size": len(current_chunk),
                        "estimated_tokens": TextChunker.estimate_tokens(current_chunk),
                        "method": "semantic"
                    })
                    chunk_id += 1
                
                # Start new chunk with overlap from end of current
                overlap_text = current_chunk[-overlap:] if overlap > 0 else ""
                current_chunk = overlap_text + para
            else:
                # Add paragraph to current chunk
                if current_chunk:
                    current_chunk += "\n\n" + para
                else:
                    current_chunk = para
        
        # Add final chunk
        if current_chunk.strip():
            chunks.append({
                "id": f"{source_id}_chunk_{chunk_id}",
                "text": current_chunk.strip(),
                "source_url": source_url,
                "source_id": source_id,
                "chunk_index": chunk_id,
                "size": len(current_chunk),
                "estimated_tokens": TextChunker.estimate_tokens(current_chunk),
                "method": "semantic"
            })
        
        return chunks
    
    @staticmethod
    def chunk_documents(
        documents: List[Dict],
        chunk_method: str = "semantic",
        chunk_size: int = 512,
        chunk_overlap: int = 50
    ) -> List[Dict]:
        """
        Chunk multiple documents
        
        Args:
            documents: List of document dictionaries with 'content' and 'url'
            chunk_method: Chunking method ('character', 'sentence', 'paragraph', 'semantic')
            chunk_size: Size parameter for chunking
            chunk_overlap: Overlap for character-based chunking
            
        Returns:
            List of all chunks from all documents
        """
        all_chunks = []
        
        for doc in documents:
            content = doc.get("content", "")
            url = doc.get("url", "")
            doc_id = doc.get("id", url)
            
            if not content.strip():
                logger.warning(f"Empty content for document {doc_id}")
                continue
            
            logger.info(f"Chunking {doc_id} using {chunk_method} method...")
            
            if chunk_method == "character":
                chunks = TextChunker.chunk_by_characters(
                    content,
                    chunk_size=chunk_size,
                    overlap=chunk_overlap,
                    source_url=url,
                    source_id=doc_id
                )
            elif chunk_method == "sentence":
                chunks = TextChunker.chunk_by_sentences(
                    content,
                    sentences_per_chunk=3,
                    source_url=url,
                    source_id=doc_id
                )
            elif chunk_method == "paragraph":
                chunks = TextChunker.chunk_by_paragraphs(
                    content,
                    source_url=url,
                    source_id=doc_id
                )
            else:  # semantic (default)
                chunks = TextChunker.chunk_by_semantic_boundaries(
                    content,
                    chunk_size=chunk_size,
                    overlap=chunk_overlap,
                    source_url=url,
                    source_id=doc_id
                )
            
            all_chunks.extend(chunks)
            logger.info(f"✓ Created {len(chunks)} chunks from {doc_id}")
        
        logger.info(f"✓ Total chunks created: {len(all_chunks)}")
        return all_chunks
