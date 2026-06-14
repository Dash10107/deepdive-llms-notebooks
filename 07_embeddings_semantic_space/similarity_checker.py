"""
Lesson 7: Interactive Semantic Similarity Checker
This CLI script demonstrates vector embedding mechanics and similarity math.
It loads a local 'all-MiniLM-L6-v2' model using the sentence-transformers package,
embeds two user-defined sentences, and computes their Cosine Similarity score.
"""

import sys
from typing import Optional
import numpy as np

def cosine_similarity(v1: np.ndarray, v2: np.ndarray) -> float:
    """Calculate the cosine similarity between two vectors."""
    dot_product = np.dot(v1, v2)
    norm_v1 = np.linalg.norm(v1)
    norm_v2 = np.linalg.norm(v2)
    if norm_v1 == 0 or norm_v2 == 0:
        return 0.0
    return float(dot_product / (norm_v1 * norm_v2))

def run_similarity_checker() -> None:
    print("=========================================================")
    print("   Local NLP: Interactive Semantic Similarity Checker    ")
    print("=========================================================")
    print("Encode textual sentences into high-dimensional vectors and")
    print("compute the Cosine Similarity score between them.")
    print("=========================================================")
    
    print("\n[~] Loading sentence-transformers ('all-MiniLM-L6-v2') locally...")
    try:
        from sentence_transformers import SentenceTransformer
        # Suppress warnings for cleaner console output
        import warnings
        warnings.filterwarnings("ignore")
        
        model = SentenceTransformer('all-MiniLM-L6-v2')
        print("[+] Model loaded successfully. Dimension size: 384")
    except ImportError:
        print("\n[Error] sentence-transformers is not installed in your environment.")
        print("        Run 'pip install sentence-transformers numpy' to resolve.")
        sys.exit(1)
    except Exception as e:
        print(f"\n[Error] Failed to load model: {e}")
        sys.exit(1)
        
    print("\nEnter sentences to check. Press Enter without text or type 'exit' to quit.\n")
    
    while True:
        try:
            text1 = input("Sentence 1 > ").strip()
            if not text1 or text1.lower() == 'exit':
                break
                
            text2 = input("Sentence 2 > ").strip()
            if not text2 or text2.lower() == 'exit':
                break
        except EOFError:
            break
            
        print("\n[~] Encoding sentences into embedding vectors...")
        try:
            embeddings = model.encode([text1, text2])
            vec1: np.ndarray = embeddings[0]
            vec2: np.ndarray = embeddings[1]
            
            similarity: float = cosine_similarity(vec1, vec2)
            
            print("-" * 57)
            print(f"  Vector Shape  : {vec1.shape} (384 dimensions)")
            print(f"  Cosine Score  : {similarity:.4f}")
            
            # Textual interpretation based on thresholds
            if similarity > 0.75:
                interpretation = "Highly Semantically Related (Close in vector space)"
            elif similarity > 0.40:
                interpretation = "Moderately Related (Share general concepts)"
            else:
                interpretation = "Weakly / Unrelated (Different semantic directions)"
                
            print(f"  Result        : {interpretation}")
            print("-" * 57)
            
            # Educational Tip
            print("Mathematical Tip:")
            print("  Cosine Similarity = (A . B) / (||A|| ||B||)")
            print("  It measures the cosine of the angle between the two vectors.")
            print("  Score of 1.0 = identical direction. Score of 0.0 = orthogonal.")
            print("-" * 57)
            
        except Exception as e:
            print(f"[Error] Failed to compute similarity: {e}")
            print("-" * 57)
            
    print("\nExiting. Happy vector space exploration!")

if __name__ == '__main__':
    try:
        run_similarity_checker()
    except KeyboardInterrupt:
        print("\n\nSession interrupted. Exiting.")
        sys.exit(0)
