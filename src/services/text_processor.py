# services/text_processor.py
import uuid
import json
import re
from typing import List, Dict, Any, Optional
from pathlib import Path
import asyncio
import os 
import sys 

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


from src.config.logging_config import get_logger, log_execution_time, CustomLoggerTracker
from src.config.config_settings import settings
from src.models.schemas import TextChunk, EmbeddingResult
from src.utilities.arabic_utils import arabic_processor


try:
    # from logger.custom_logger import CustomLoggerTracker
    custom = CustomLoggerTracker()
    logger = custom.get_logger("test_processor")
    logger.info("Custom Logger Start Working.....")

except ImportError:
    import logging
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    logger = logging.getLogger("text_processor")
    logger.info("Using standard logger - custom logger not available")



from src.config.config_settings import settings
from src.config.logging_config import get_logger, log_execution_time
from src.models.schemas import TextChunk
from src.utilities.arabic_utils import arabic_processor

class TextProcessor:
    def __init__(self):
        self.logger = get_logger(__name__)
    
    @log_execution_time
    async def process_and_chunk_text(
        self, 
        text: str, 
        source_file: str,
        metadata: Optional[Dict[str, Any]] = None
    ) -> List[TextChunk]:
        """Process text and split into chunks with per-page linkage when available."""
        
        if not text or len(text.strip()) < settings.MIN_CHUNK_SIZE:
            self.logger.warning(f"Text too short for processing: {len(text)} characters")
            return []
        
        try:
            self.logger.info(f"Processing text from {source_file}")
            
            # Split by OCR page markers first to preserve page linkage
            pages: List[tuple[int, str]] = self._split_by_page_markers(text)
            if not pages:
                # Fallback to single page when no markers were found
                pages = [(1, text)]
            
            text_chunks: List[TextChunk] = []
            global_chunk_index = 0
            base_metadata = metadata or {}
            
            for page_num, page_text in pages:
                # Clean page text
                cleaned_page_text = self._clean_text(page_text)
                
                # Skip empty pages
                if not cleaned_page_text.strip():
                    continue
                
                # Get page text statistics once per page
                text_stats = arabic_processor.get_text_statistics(cleaned_page_text)
                
                # Split page into chunks
                page_chunks = await self._split_text_into_chunks(cleaned_page_text)
                
                # Create TextChunk objects
                for i, chunk_text in enumerate(page_chunks):
                    if len(chunk_text.strip()) >= settings.MIN_CHUNK_SIZE:
                        chunk_id = str(uuid.uuid4())
                        
                        keywords = arabic_processor.extract_keywords(chunk_text, top_k=5)
                        
                        chunk_metadata = base_metadata.copy()
                        chunk_metadata.update({
                            "source_file": source_file,
                            "text_stats": text_stats,
                            "processing_method": "semantic_chunking",
                            "chunk_length": len(chunk_text),
                            "keywords": keywords,
                            "language": arabic_processor.detect_language(chunk_text),
                            "chunk_number": global_chunk_index + 1,
                            "page": page_num,
                        })
                        
                        text_chunk = TextChunk(
                            id=chunk_id,
                            text=chunk_text.strip(),
                            metadata=chunk_metadata,
                            chunk_index=global_chunk_index,
                            source_file=source_file,
                            page_number=page_num,
                        )
                        
                        text_chunks.append(text_chunk)
                        global_chunk_index += 1
            
            self.logger.info(f"Created {len(text_chunks)} chunks from {source_file}")
            
            # Save chunks to files
            await self._save_chunks_to_files(text_chunks, source_file)
            
            return text_chunks
            
        except Exception as e:
            self.logger.error(f"Error processing text: {str(e)}")
            raise
    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize text"""
        # Remove multiple consecutive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove page numbers and headers/footers patterns
        text = re.sub(r'\n\s*\d+\s*\n', '\n', text)
        text = re.sub(r'\n\s*صفحة\s*\d+\s*\n', '\n', text)
        
        # Clean using Arabic processor
        text = arabic_processor.clean_arabic_text(text)
        
        # Remove very short lines (likely noise)
        lines = text.split('\n')
        cleaned_lines = [line for line in lines if len(line.strip()) > 5]
        
        return '\n'.join(cleaned_lines).strip()
    
    async def _split_text_into_chunks(self, text: str) -> List[str]:
        """Split text into semantic chunks"""
        # First, try to split by natural boundaries
        chunks = await self._semantic_chunking(text)
        
        # If chunks are too large, apply sliding window
        final_chunks = []
        for chunk in chunks:
            if len(chunk) <= settings.CHUNK_SIZE:
                final_chunks.append(chunk)
            else:
                # Split large chunks using sliding window
                sub_chunks = self._sliding_window_split(chunk)
                final_chunks.extend(sub_chunks)
        
        return final_chunks
    
    async def _semantic_chunking(self, text: str) -> List[str]:
        """Split text based on semantic boundaries"""
        # Split by paragraphs first
        paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
        
        chunks = []
        current_chunk = ""
        
        for paragraph in paragraphs:
            # If adding this paragraph would exceed chunk size
            if len(current_chunk) + len(paragraph) > settings.CHUNK_SIZE:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                    current_chunk = paragraph
                else:
                    # Paragraph itself is too long, split it
                    sentences = arabic_processor.segment_sentences(paragraph)
                    for sentence in sentences:
                        if len(current_chunk) + len(sentence) > settings.CHUNK_SIZE:
                            if current_chunk:
                                chunks.append(current_chunk.strip())
                            current_chunk = sentence
                        else:
                            current_chunk += " " + sentence if current_chunk else sentence
            else:
                current_chunk += "\n\n" + paragraph if current_chunk else paragraph
        
        if current_chunk:
            chunks.append(current_chunk.strip())
        
        return chunks
    
    def _sliding_window_split(self, text: str) -> List[str]:
        """Split text using sliding window approach"""
        words = text.split()
        chunks = []
        
        # Estimate words per chunk (roughly)
        avg_word_length = sum(len(word) for word in words) / len(words) if words else 10
        words_per_chunk = int(settings.CHUNK_SIZE / avg_word_length)
        overlap_words = int(settings.CHUNK_OVERLAP / avg_word_length)
        
        start = 0
        while start < len(words):
            end = min(start + words_per_chunk, len(words))
            chunk_words = words[start:end]
            chunk_text = ' '.join(chunk_words)
            
            if len(chunk_text.strip()) >= settings.MIN_CHUNK_SIZE:
                chunks.append(chunk_text)
            
            if end >= len(words):
                break
            
            start = end - overlap_words if overlap_words > 0 else end
        
        return chunks

    def _split_by_page_markers(self, text: str) -> List[tuple[int, str]]:
        """Split OCR text by markers like '--- Page N ---' and return list of (page, content)."""
        try:
            parts = re.split(r"---\s*Page\s*(\d+)\s*---", text)
            if len(parts) <= 1:
                return []
            # parts structure: [pre, page1, content1, page2, content2, ...]
            result: List[tuple[int, str]] = []
            # Skip leading preface if exists (parts[0])
            for i in range(1, len(parts), 2):
                try:
                    page_num = int(parts[i])
                except ValueError:
                    page_num = 1
                content = parts[i + 1] if i + 1 < len(parts) else ""
                result.append((page_num, content))
            return result
        except Exception:
            return []
    
    async def _save_chunks_to_files(self, chunks: List[TextChunk], source_file: str):
        """Save chunks to individual files"""
        try:
            # Create directory for this document's chunks
            doc_name = Path(source_file).stem
            chunks_dir = Path(settings.CHUNKS_DIR) / doc_name
            chunks_dir.mkdir(parents=True, exist_ok=True)
            
            # Save each chunk
            for chunk in chunks:
                chunk_file = chunks_dir / f"chunk_{chunk.chunk_index:04d}.json"
                
                chunk_data = {
                    "id": chunk.id,
                    "text": chunk.text,
                    "metadata": chunk.metadata,
                    "chunk_index": chunk.chunk_index,
                    "source_file": chunk.source_file
                }
                
                with open(chunk_file, 'w', encoding='utf-8') as f:
                    json.dump(chunk_data, f, ensure_ascii=False, indent=2)
            
            # Save summary file
            summary_file = chunks_dir / "summary.json"
            summary_data = {
                "source_file": source_file,
                "total_chunks": len(chunks),
                "chunk_files": [f"chunk_{i:04d}.json" for i in range(len(chunks))],
                "processing_settings": {
                    "chunk_size": settings.CHUNK_SIZE,
                    "chunk_overlap": settings.CHUNK_OVERLAP,
                    "min_chunk_size": settings.MIN_CHUNK_SIZE
                }
            }
            
            with open(summary_file, 'w', encoding='utf-8') as f:
                json.dump(summary_data, f, ensure_ascii=False, indent=2)
            
            self.logger.info(f"Saved {len(chunks)} chunks to {chunks_dir}")
            
        except Exception as e:
            self.logger.error(f"Error saving chunks: {str(e)}")
            raise
    
    async def load_chunks_from_files(self, source_file: str) -> List[TextChunk]:
        """Load chunks from saved files"""
        try:
            doc_name = Path(source_file).stem
            chunks_dir = Path(settings.CHUNKS_DIR) / doc_name
            
            if not chunks_dir.exists():
                self.logger.warning(f"Chunks directory not found: {chunks_dir}")
                return []
            
            summary_file = chunks_dir / "summary.json"
            if not summary_file.exists():
                self.logger.warning(f"Summary file not found: {summary_file}")
                return []
            
            with open(summary_file, 'r', encoding='utf-8') as f:
                summary = json.load(f)
            
            chunks = []
            for chunk_file_name in summary["chunk_files"]:
                chunk_file = chunks_dir / chunk_file_name
                if chunk_file.exists():
                    with open(chunk_file, 'r', encoding='utf-8') as f:
                        chunk_data = json.load(f)
                    
                    chunk = TextChunk(
                        id=chunk_data["id"],
                        text=chunk_data["text"],
                        metadata=chunk_data["metadata"],
                        chunk_index=chunk_data["chunk_index"],
                        source_file=chunk_data["source_file"]
                    )
                    chunks.append(chunk)
            
            self.logger.info(f"Loaded {len(chunks)} chunks from {chunks_dir}")
            return chunks
            
        except Exception as e:
            self.logger.error(f"Error loading chunks: {str(e)}")
            return []
    
    async def get_chunk_statistics(self, chunks: List[TextChunk]) -> Dict[str, Any]:
        """Get statistics about the chunks"""
        if not chunks:
            return {}
        
        chunk_lengths = [len(chunk.text) for chunk in chunks]
        languages = [chunk.metadata.get("language", "unknown") for chunk in chunks]
        
        stats = {
            "total_chunks": len(chunks),
            "avg_chunk_length": sum(chunk_lengths) / len(chunk_lengths),
            "min_chunk_length": min(chunk_lengths),
            "max_chunk_length": max(chunk_lengths),
            "total_text_length": sum(chunk_lengths),
            "language_distribution": {}
        }
        
        # Count languages
        for lang in languages:
            stats["language_distribution"][lang] = stats["language_distribution"].get(lang, 0) + 1
        
        return stats


# Global text processor instance
text_processor = TextProcessor()

if __name__=="__main__":
    pass