"""
Lesson 4: Interactive Reasoning Solver
This CLI script demonstrates the impact of Chain-of-Thought (CoT) prompting
on logical and mathematical reasoning tasks. It submits a logic puzzle or math
problem to the Google GenAI SDK using both Standard Direct and CoT modes,
visualizing the step-by-step reasoning difference.
"""

import os
import sys
from typing import Optional
import google.generativeai as genai

def run_reasoning_solver() -> None:
    print("=========================================================")
    print("   Google Gemini API: Interactive Reasoning Solver      ")
    print("=========================================================")
    print("Compare Standard Direct prompting against Chain of Thought")
    print("to see how eliciting reasoning paths improves accuracy.")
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
        model = genai.GenerativeModel(model_name)
    except Exception as e:
        print(f"[Error] Failed to initialize GenerativeModel '{model_name}': {e}")
        sys.exit(1)

    print(f"\n[+] Successfully connected to Google GenAI API ({model_name}).")
    
    # 2. Get User Input
    print("\nEnter a logical word puzzle or math question.")
    puzzle: str = input("Puzzle (default: 'If John has 5 apples and eats 2, then buys 3 times the amount he has left, how many apples does he have?'): ").strip()
    if not puzzle:
        puzzle = "If John has 5 apples and eats 2, then buys 3 times the amount he has left, how many apples does he have?"
        print(f" -> Using default: '{puzzle}'")

    # Construct Prompts
    # A. Standard Prompt
    standard_prompt = (
        f"Solve this math/logic puzzle. Output only the final numerical or short answer "
        f"without explanation.\n"
        f"Puzzle: {puzzle}"
    )
    
    # B. Chain of Thought Prompt
    cot_prompt = (
        f"Solve this math/logic puzzle. Provide a detailed, step-by-step reasoning explanation "
        f"of how you arrive at your conclusion, and then state the final answer clearly.\n"
        f"Puzzle: {puzzle}"
    )

    print("\n[~] Running Standard Direct Prompt (Forcing direct response)...")
    std_output = ""
    try:
        std_res = model.generate_content(
            standard_prompt,
            generation_config=genai.types.GenerationConfig(temperature=0.0)
        )
        std_output = std_res.text.strip()
    except Exception as e:
        std_output = f"Error: {e}"
        
    print("[~] Running Chain of Thought Prompt (Eliciting step reasoning)...")
    cot_output = ""
    try:
        cot_res = model.generate_content(
            cot_prompt,
            generation_config=genai.types.GenerationConfig(temperature=0.0)
        )
        cot_output = cot_res.text.strip()
    except Exception as e:
        cot_output = f"Error: {e}"

    # Output Results
    print("\n" + "=" * 60)
    print("                     REASONING COMPARISON")
    print("=" * 60)
    print("Standard Direct Output:")
    print("-" * 60)
    print(std_output)
    print("=" * 60)
    print("Chain of Thought Output:")
    print("-" * 60)
    print(cot_output)
    print("=" * 60)
    
    # Educational Tip
    print("\nEducational Insight:")
    print(" - Forcing direct answers often leads to errors on logical or multi-step tasks.")
    print("   This is because the model must compute the next token in a single pass without")
    print("   working memory space.")
    print(" - Chain of Thought (CoT) provides 'scratchpad' tokens where the model computes")
    print("   intermediate logical steps, significantly raising reasoning accuracy.")
    print("-" * 60)

if __name__ == '__main__':
    try:
        run_reasoning_solver()
    except KeyboardInterrupt:
        print("\n\nSession interrupted. Exiting.")
        sys.exit(0)
