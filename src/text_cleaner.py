"""
Text Cleaning & Preprocessing Module
Cleans and normalizes extracted text content
"""
import re
import logging
from typing import List
from bs4 import BeautifulSoup

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TextCleaner:
    """
    Cleans and preprocesses text content
    """
    
    @staticmethod
    def remove_html_tags(text: str) -> str:
        """
        Remove HTML tags from text
        
        Args:
            text: Text with HTML
            
        Returns:
            Cleaned text
        """
        soup = BeautifulSoup(text, "html.parser")
        return soup.get_text()
    
    @staticmethod
    def normalize_whitespace(text: str) -> str:
        """
        Normalize whitespace (multiple spaces, newlines, tabs)
        
        Args:
            text: Input text
            
        Returns:
            Text with normalized whitespace
        """
        # Replace multiple newlines with double newline
        text = re.sub(r'\n\n+', '\n\n', text)
        
        # Replace multiple spaces with single space
        text = re.sub(r' +', ' ', text)
        
        # Remove tabs
        text = re.sub(r'\t+', ' ', text)
        
        # Strip leading/trailing whitespace
        text = text.strip()
        
        return text
    
    @staticmethod
    def remove_special_characters(text: str, keep_punctuation: bool = True) -> str:
        """
        Remove special characters
        
        Args:
            text: Input text
            keep_punctuation: Keep . , ! ? - if True
            
        Returns:
            Cleaned text
        """
        if keep_punctuation:
            # Keep alphanumeric, punctuation, and basic symbols
            text = re.sub(r'[^\w\s\.\,\!\?\-\(\)\:\;\"\']', '', text)
        else:
            # Remove all non-alphanumeric except spaces
            text = re.sub(r'[^\w\s]', '', text)
        
        return text
    
    @staticmethod
    def remove_urls(text: str) -> str:
        """
        Remove URLs from text
        
        Args:
            text: Input text
            
        Returns:
            Text without URLs
        """
        # Remove URLs
        text = re.sub(
            r'https?://(?:www\.)?[-a-zA-Z0-9@:%._\+~#=]{1,256}\.[a-zA-Z0-9()]{1,6}\b(?:[-a-zA-Z0-9()@:%_\+.~#?&/=]*)',
            '',
            text
        )
        
        # Remove www links
        text = re.sub(r'www\.[a-zA-Z0-9\-\.]+\.[a-zA-Z]{2,}', '', text)
        
        return text
    
    @staticmethod
    def remove_emails(text: str) -> str:
        """
        Remove email addresses from text
        
        Args:
            text: Input text
            
        Returns:
            Text without emails
        """
        text = re.sub(r'[\w\.-]+@[\w\.-]+\.\w+', '', text)
        return text
    
    @staticmethod
    def remove_numbers_only_lines(text: str) -> str:
        """
        Remove lines that contain only numbers or page numbers
        
        Args:
            text: Input text
            
        Returns:
            Cleaned text
        """
        lines = text.split('\n')
        cleaned_lines = [
            line for line in lines 
            if not re.match(r'^\d+$', line.strip())
        ]
        return '\n'.join(cleaned_lines)
    
    @staticmethod
    def remove_duplicate_lines(text: str) -> str:
        """
        Remove duplicate consecutive lines
        
        Args:
            text: Input text
            
        Returns:
            Text without duplicate lines
        """
        lines = text.split('\n')
        cleaned_lines = []
        prev_line = None
        
        for line in lines:
            if line.strip() != prev_line:
                cleaned_lines.append(line)
                prev_line = line.strip()
        
        return '\n'.join(cleaned_lines)
    
    @staticmethod
    def remove_short_lines(text: str, min_length: int = 10) -> str:
        """
        Remove very short lines (likely noise)
        
        Args:
            text: Input text
            min_length: Minimum line length to keep
            
        Returns:
            Cleaned text
        """
        lines = text.split('\n')
        cleaned_lines = [
            line for line in lines
            if len(line.strip()) >= min_length
        ]
        return '\n'.join(cleaned_lines)
    
    @staticmethod
    def clean_text(text: str, config: dict = None) -> str:
        """
        Apply all cleaning operations
        
        Args:
            text: Input text
            config: Configuration dictionary for cleaning options
            
        Returns:
            Cleaned text
        """
        if config is None:
            config = {
                "remove_html": True,
                "remove_urls": True,
                "remove_emails": True,
                "normalize_whitespace": True,
                "remove_special_chars": False,  # Keep punctuation
                "remove_numbers_only": True,
                "remove_duplicates": True,
                "remove_short_lines": True,
                "min_line_length": 10
            }
        
        logger.info("Starting text cleaning...")
        original_length = len(text)
        
        # Remove HTML
        if config.get("remove_html", True):
            text = TextCleaner.remove_html_tags(text)
        
        # Remove URLs
        if config.get("remove_urls", True):
            text = TextCleaner.remove_urls(text)
        
        # Remove emails
        if config.get("remove_emails", True):
            text = TextCleaner.remove_emails(text)
        
        # Normalize whitespace
        if config.get("normalize_whitespace", True):
            text = TextCleaner.normalize_whitespace(text)
        
        # Remove special characters
        if config.get("remove_special_chars", False):
            text = TextCleaner.remove_special_characters(text)
        
        # Remove number-only lines
        if config.get("remove_numbers_only", True):
            text = TextCleaner.remove_numbers_only_lines(text)
        
        # Remove duplicate lines
        if config.get("remove_duplicates", True):
            text = TextCleaner.remove_duplicate_lines(text)
        
        # Remove short lines
        if config.get("remove_short_lines", True):
            min_len = config.get("min_line_length", 10)
            text = TextCleaner.remove_short_lines(text, min_len)
        
        # Final whitespace normalization
        text = TextCleaner.normalize_whitespace(text)
        
        final_length = len(text)
        reduction = ((original_length - final_length) / original_length) * 100
        
        logger.info(f"Text cleaned: {original_length} → {final_length} chars ({reduction:.1f}% reduction)")
        
        return text


def clean_text(text: str) -> str:
    """
    Convenience function to clean text
    
    Args:
        text: Input text
        
    Returns:
        Cleaned text
    """
    return TextCleaner.clean_text(text)
