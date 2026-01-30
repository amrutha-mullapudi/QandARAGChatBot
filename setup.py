#!/usr/bin/env python3
"""
Setup script for RAG system
Initializes directories and checks dependencies
"""
import sys
import subprocess
from pathlib import Path

def check_python_version():
    """Check Python version"""
    if sys.version_info < (3, 8):
        print("❌ Python 3.8+ required")
        sys.exit(1)
    print(f"✓ Python {sys.version.split()[0]}")

def check_directories():
    """Create necessary directories"""
    dirs = [
        "src",
        "config", 
        "data",
        "data/chroma_db",
        "scripts",
        "examples"
    ]
    
    for dir_path in dirs:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
        print(f"✓ Directory: {dir_path}")

def check_env_file():
    """Check if .env file exists"""
    if not Path(".env").exists():
        if Path(".env.example").exists():
            print("⚠️  .env file not found")
            print("   Creating from .env.example...")
            with open(".env.example", "r") as f:
                template = f.read()
            with open(".env", "w") as f:
                f.write(template)
            print("✓ Created .env file (please configure OPENAI_API_KEY)")
        else:
            print(".env.example not found")
    else:
        print("✓ .env file exists")

def check_dependencies():
    """Check if dependencies are installed"""
    try:
        import fastapi
        import uvicorn
        import bs4
        import requests
        import sentence_transformers
        import chromadb
        import openai
        
        print("✓ All dependencies installed")
        return True
    except ImportError as e:
        print("   Run: pip install -r requirements.txt")
        return False

def main():
    print("="*60)
    print("RAG Q&A SYSTEM - SETUP")
    print("="*60 + "\n")
    
    print("Checking Python version...")
    check_python_version()
    print()
    
    print("Creating directories...")
    check_directories()
    print()
    
    print("Checking .env file...")
    check_env_file()
    print()
    
    print("Checking dependencies...")
    deps_ok = check_dependencies()
    print()
    
    if deps_ok:
        print("="*60)
        print("✓ SETUP COMPLETE!")
        print("="*60)
        print("\nNext steps:")
        print("1. Configure .env file with your OpenAI API key")
        print("2. Run: python examples/quickstart.py")
        print("3. Or: python scripts/ingest.py <website_url>")
    else:
        print("="*60)
        print("❌ SETUP INCOMPLETE")
        print("="*60)
        print("\nPlease install dependencies:")
        print("pip install -r requirements.txt")
    
    return 0 if deps_ok else 1

if __name__ == "__main__":
    sys.exit(main())
