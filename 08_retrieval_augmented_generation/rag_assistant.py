"""
Lesson 8: Interactive RAG Assistant
This CLI script demonstrates a complete Retrieval-Augmented Generation (RAG) pipeline.
It reads a local text file ('employee_handbook.txt'), splits it into document sections,
encodes each section to vectors locally using 'sentence-transformers', retrieves the
most relevant chunk using Cosine Similarity, and prompts Google Gemini to write a
grounded answer backed strictly by the retrieved snippet.
"""

import os
import sys
from typing import List, Optional
import numpy as np
import google.generativeai as genai

def cosine_similarity(v1: np.ndarray, v2: np.ndarray) -> float:
    """Calculate the cosine similarity between two vectors."""
    dot_product = np.dot(v1, v2)
    norm_v1 = np.linalg.norm(v1)
    norm_v2 = np.linalg.norm(v2)
    if norm_v1 == 0 or norm_v2 == 0:
        return 0.0
    return float(dot_product / (norm_v1 * norm_v2))

def run_rag_assistant() -> None:
    print("=========================================================")
    print("   Google Gemini API & Local Vector Search: RAG Assistant")
    print("=========================================================")
    print("Read a local policy guide, build a vector database index,")
    print("and run query retrieval + answer synthesis passes.")
    print("=========================================================")

    # 1. Load and Configure Google GenAI SDK
    api_key: Optional[str] = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        print("\n[!] GOOGLE_API_KEY environment variable not found.")
        api_key = input("Please enter your Google API Key: ").strip()
    
    if not api_key:
        print("[Error] A valid Google API Key is required to run this script.")
        sys.exit(1)
        
    genai.configure(api_key=api_key)
    
    # Standard generation model
    model_name: str = 'gemini-2.5-flash'
    try:
        gemini_model = genai.GenerativeModel(model_name)
    except Exception as e:
        print(f"[Error] Failed to initialize GenerativeModel '{model_name}': {e}")
        sys.exit(1)
        
    # 2. Load Local Embedding Model
    print("\n[~] Loading sentence-transformers ('all-MiniLM-L6-v2') locally...")
    try:
        from sentence_transformers import SentenceTransformer
        import warnings
        warnings.filterwarnings("ignore")
        
        embed_model = SentenceTransformer('all-MiniLM-L6-v2')
        print("[+] Embedding model loaded successfully.")
    except ImportError:
        print("\n[Error] sentence-transformers is not installed in your environment.")
        print("        Run 'pip install sentence-transformers numpy' to resolve.")
        sys.exit(1)
        
    # 3. Read and Index Document chunks
    script_dir: str = os.path.dirname(os.path.abspath(__file__))
    handbook_path: str = os.path.join(script_dir, "employee_handbook.txt")
    if not os.path.exists(handbook_path):
        print(f"\n[Error] Employee handbook file not found at: {handbook_path}")
        print("        Please ensure 'employee_handbook.txt' exists in the folder.")
        sys.exit(1)
        
    print(f"\n[~] Reading handbook: '{os.path.basename(handbook_path)}'...")
    try:
        with open(handbook_path, "r", encoding="utf-8") as f:
            content: str = f.read()
    except Exception as e:
        print(f"[Error] Failed to read handbook: {e}")
        sys.exit(1)
        
    # Split content by sections (double newlines)
    chunks: List[str] = [c.strip() for c in content.split("\n\n") if c.strip()]
    if not chunks:
        print("[Error] Handbook file is empty or lacks formatting delimiters.")
        sys.exit(1)
        
    print(f"[+] Chunked handbook into {len(chunks)} sections.")
    print("[~] Generating dense vector embeddings for sections...")
    try:
        chunk_embeddings: np.ndarray = embed_model.encode(chunks)
        print("[+] Database indexed successfully. Vector search is online.")
    except Exception as e:
        print(f"[Error] Failed to encode database chunks: {e}")
        sys.exit(1)
        
    print("\nAsk questions about company policy. Press Enter or type 'exit' to quit.\n")
    
    while True:
        try:
            query = input("Query > ").strip()
        except EOFError:
            break
            
        if not query or query.lower() == 'exit':
            print("\nExiting. Keep building RAG applications!")
            break
            
        print("[~] Embedding query & searching semantic index...")
        try:
            query_vector: np.ndarray = embed_model.encode([query])[0]
            
            # Calculate Cosine Similarities against all handbook chunks
            similarities: List[float] = [
                cosine_similarity(query_vector, chunk_vec) for chunk_vec in chunk_embeddings
            ]
            best_idx: int = int(np.argmax(similarities))
            best_score: float = similarities[best_idx]
            best_chunk: str = chunks[best_idx]
            
            print(f" [+] Retrieved Top Section (Score: {best_score:.4f})")
            print("-" * 57)
            print("Retrieved Context Fragment:")
            print('"""')
            print(best_chunk if len(best_chunk) < 250 else f"{best_chunk[:250]}...")
            print('"""')
            print("-" * 57)
            
            # Synthesis Phase: Prompt constraints forcing groundedness
            prompt = (
                f"You are an HR Assistant. Answer the employee's query using strictly the "
                f"provided context snippet. If the answer is not supported by the context, "
                f"state 'I cannot find that information in the employee handbook.'\n\n"
                f"Context:\n{best_chunk}\n\n"
                f"Query: {query}\n\n"
                f"Answer:"
            )
            
            print("[~] Submitting context and query to Gemini for grounded answer...")
            response = gemini_model.generate_content(
                prompt,
                generation_config=genai.types.GenerationConfig(temperature=0.0)
            )
            
            print("\n" + "=" * 60)
            print("                        HR RESPONSE")
            print("-" * 60)
            print(response.text.strip())
            print("=" * 60 + "\n")
            
        except Exception as e:
            print(f"[Error] Failed to run RAG steps: {e}\n")

if __name__ == '__main__':
    try:
        run_rag_assistant()
    except KeyboardInterrupt:
        print("\n\nSession interrupted. Exiting.")
        sys.exit(0)
