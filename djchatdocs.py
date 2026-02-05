#!/usr/bin/env python3
"""
Author:- Deepak K Jha

Main Script - Reads documents from sample_docs folder and enables chat.

Works with Anthropic LLM Backend.

"""

import os
import sys
from pathlib import Path

# Add the src directory to Python path
sys.path.insert(0, str(Path(__file__).parent / "src"))
sys.path.insert(0, str(Path(__file__).parent))


def get_documents():
    """Get all supported documents from sample_docs folder."""
    docs_dir = Path("./sample_docs")
    
    if not docs_dir.exists():
        docs_dir.mkdir(exist_ok=True)
        print(f"\n⚠ Created '{docs_dir}' folder.")
        print("  Please add your PDF, MD, DOCX, TXT, or HTML files there.")
        return []
    
    # Supported extensions
    extensions = ['.pdf', '.md', '.txt', '.docx', '.html', '.htm']
    
    files = []
    for ext in extensions:
        files.extend(docs_dir.glob(f"*{ext}"))
    
    return [str(f) for f in files]


def run_chat():
    print("=" * 50)
    print("  Chat With Your Docs")
    print("=" * 50)
    
    if not os.getenv("ANTHROPIC_API_KEY"):
        print("\n⚠ ANTHROPIC_API_KEY not set")
        print("Set with: export ANTHROPIC_API_KEY='your-key'")
        return
    
    # Get documents
    print("\n1. Scanning sample_docs folder...")
    files = get_documents()
    
    if not files:
        print("\n   No documents found in sample_docs/")
        print("   Add your PDF, MD, DOCX, TXT, or HTML files and run again.")
        return
    
    print(f"   Found {len(files)} document(s):")
    for f in files:
        print(f"   - {Path(f).name}")
    
    # Initialize RAG
    print("\n2. Initializing RAG system...")
    from rag_system import RAGSystem, RAGConfig
    
    config = RAGConfig(chunk_size=256, top_k=3)
    rag = RAGSystem(config)
    
    # Ingest documents
    print("\n3. Ingesting documents...")
    result = rag.ingest(files)
    print(f"   ✓ {len(result['ok'])} files, {result['chunks']} chunks")
    
    if result['fail']:
        print(f"   ✗ Failed: {[f['file'] for f in result['fail']]}")
    
    # Interactive chat
    print("\n4. Ready to chat! (type 'quit' to exit)\n")
    print("-" * 50)
    
    while True:
        try:
            q = input("\nYou: ").strip()
            if q.lower() in ['quit', 'exit', 'q']:
                break
            if not q:
                continue
            
            r = rag.query(q)
            print(f"\nAssistant: {r['answer']}")
            
            if r.get('sources'):
                print(f"\n[Sources: {', '.join(r['sources'])}]")
                
        except (KeyboardInterrupt, EOFError):
            break
    
    print("\nGoodbye!")


if __name__ == "__main__":
    run_chat()
