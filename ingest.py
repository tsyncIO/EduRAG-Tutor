#!/usr/bin/env python3
"""
Simple ingestion script.
Run this once to build the knowledge base.
"""
import sys
from pathlib import Path

# Add app to path
sys.path.insert(0, str(Path(__file__).parent))

from app.rag.ingest import SimpleIngestor
from langchain_text_splitters import RecursiveCharacterTextSplitter

def main():
    """Main ingestion function."""
    print("🧠 Math RAG Chatbot - Ingestion")
    print("="*50)
    
    # Check for curriculum
    curriculum_path = Path("./data/curriculum")
    
    if not curriculum_path.exists():
        print(f"❌ Directory not found: {curriculum_path}")
        print(f"\n📁 Creating directory...")
        curriculum_path.mkdir(parents=True)
        
        # Create example file
        example_file = curriculum_path / "Grade3_Addition_Basics.txt"
        example_content = """Grade 3 Mathematics - Addition

Learning Objectives:
1. Add two-digit numbers with regrouping
2. Understand place value in addition
3. Solve word problems involving addition

Key Concepts:
- Regrouping (carrying): When the sum in a column is 10 or more
- Place value: Ones, tens, hundreds
- Addition strategies: Counting on, using number lines

Example: 27 + 35
Step 1: Add ones column: 7 + 5 = 12
Step 2: Write 2 in ones place, carry 1 to tens
Step 3: Add tens column: 2 + 3 + 1 = 6
Step 4: Answer: 62"""
        
        with open(example_file, "w") as f:
            f.write(example_content)
        
        print(f"✅ Created example file: {example_file.name}")
        print(f"\n💡 Add your own curriculum files to {curriculum_path}")
        print("   Supported formats: PDF, TXT, MD")
        print("   Naming: GradeX_Topic_Description.ext (e.g., Grade3_Addition.pdf)")
        return
    
    # Run ingestion
    ingestor = SimpleIngestor()
    vector_store = ingestor.ingest()
    
    if vector_store:
        print("\n🎉 Ingestion successful!")
        print("\n🚀 Next steps:")
        print("1. Start the app: uvicorn app.main:app --reload")
        print("2. Visit: http://127.0.0.1:8000")
        print("3. Ask questions like: How do I add 27 and 35?")
    else:
        print("\n❌ Ingestion failed. Check logs for details.")

if __name__ == "__main__":
    main()