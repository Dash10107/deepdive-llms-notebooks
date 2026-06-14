"""
Lesson 10: Interactive Scorecard Evaluator
This CLI script demonstrates quantitative evaluation metrics for LLM outputs.
It loads a reference/candidate test set ('eval_dataset.json') and computes
BLEU-1 (precision-oriented) and ROUGE-1 (recall-oriented) unigram scores,
visualizing the final evaluation scorecard in a structured terminal table.
"""

import os
import sys
import json
import re
import math
from typing import List, Dict, Any

def get_ngrams(text: str, n: int) -> List[str]:
    """Helper function to clean text and split into n-grams."""
    # Strip punctuation and lower-case words
    words = re.sub(r'[^a-zA-Z0-9\s]', '', text.lower()).split()
    if len(words) < n:
        return []
    return [" ".join(words[i:i+n]) for i in range(len(words)-n+1)]

def calculate_rouge_1(candidate: str, reference: str) -> float:
    """Calculate ROUGE-1 unigram recall score."""
    cand_grams = get_ngrams(candidate, 1)
    ref_grams = get_ngrams(reference, 1)
    
    if not ref_grams:
        return 0.0
        
    matching_grams = [g for g in cand_grams if g in ref_grams]
    # ROUGE recall = unique matched grams / unique reference grams
    return len(set(matching_grams)) / len(set(ref_grams))

def calculate_bleu_1(candidate: str, reference: str) -> float:
    """Calculate BLEU-1 unigram precision score with brevity penalty."""
    cand_grams = get_ngrams(candidate, 1)
    ref_grams = get_ngrams(reference, 1)
    
    if not cand_grams:
        return 0.0
        
    matching_grams = [g for g in cand_grams if g in ref_grams]
    # BLEU precision = matched tokens (with repetition) / total candidate tokens
    precision = len(matching_grams) / len(cand_grams)
    
    # Brevity Penalty: Penalizes short outputs that get high precision by luck
    c = len(cand_grams)
    r = len(ref_grams)
    bp = 1.0 if c > r else (math.exp(1 - r / c) if c > 0 else 0.0)
    
    return precision * bp

def run_scorecard_evaluator() -> None:
    print("=========================================================")
    print("   NLP Evaluation Metrics: Interactive Scorecard         ")
    print("=========================================================")
    print("Load reference-candidate pairs and calculate BLEU-1")
    print("(precision-focused) and ROUGE-1 (recall-focused) scores.")
    print("=========================================================")

    # 1. Load dataset
    script_dir: str = os.path.dirname(os.path.abspath(__file__))
    dataset_path: str = os.path.join(script_dir, "eval_dataset.json")
    if not os.path.exists(dataset_path):
        print(f"[Error] Dataset file not found at: {dataset_path}")
        print("        Ensure 'eval_dataset.json' exists in this directory.")
        sys.exit(1)
        
    try:
        with open(dataset_path, "r", encoding="utf-8") as f:
            cases: List[Dict[str, Any]] = json.load(f)
    except Exception as e:
        print(f"[Error] Failed to read dataset: {e}")
        sys.exit(1)
        
    print(f"\n[+] Loaded {len(cases)} evaluation test case(s) from 'eval_dataset.json'.")
    print("-" * 85)
    print(f"{'ID':<3} | {'BLEU-1':<8} | {'ROUGE-1':<8} | {'Candidate Text Summary':<55}")
    print("-" * 85)
    
    total_bleu = 0.0
    total_rouge = 0.0
    
    for case in cases:
        cid = case.get("id", 0)
        cand = case.get("candidate", "")
        ref = case.get("reference", "")
        
        bleu = calculate_bleu_1(cand, ref)
        rouge = calculate_rouge_1(cand, ref)
        
        total_bleu += bleu
        total_rouge += rouge
        
        # Format text for display
        cand_trunc = cand[:50] + "..." if len(cand) > 50 else cand
        print(f"{cid:<3} | {bleu:<8.4f} | {rouge:<8.4f} | {cand_trunc:<55}")
        
    avg_bleu = total_bleu / len(cases) if cases else 0.0
    avg_rouge = total_rouge / len(cases) if cases else 0.0
    
    print("-" * 85)
    print(f"AVERAGES: BLEU-1 = {avg_bleu:.4f} | ROUGE-1 = {avg_rouge:.4f}")
    print("-" * 85)
    
    # Educational Tip
    print("\nEvaluation Insight:")
    print(" - BLEU measures precision: How many words in the Candidate are in the Reference?")
    print("   Brevity Penalty prevents short, single-word answers from scoring 1.0.")
    print(" - ROUGE measures recall: How many words in the Reference did the Candidate cover?")
    print(" - Notice Case 2: The meaning is similar but words differ, causing lower scores.")
    print("   This is why modern workflows supplement n-gram overlaps with LLM-as-a-Judge metrics.")
    print("-" * 85)

if __name__ == '__main__':
    try:
        run_scorecard_evaluator()
    except KeyboardInterrupt:
        print("\n\nSession interrupted. Exiting.")
        sys.exit(0)
