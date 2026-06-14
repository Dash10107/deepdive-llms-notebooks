"""
Lesson 5: Interactive Fact Verifier
This CLI script demonstrates factual verification techniques to reduce hallucinations.
It runs a two-step pipeline: generating a baseline draft response to a factual query,
and then requesting the model to parse, cross-check, and correct its own draft.
"""

import os
import sys
from typing import Optional
import google.generativeai as genai

def run_fact_verifier() -> None:
    print("=========================================================")
    print("   Google Gemini API: Interactive Fact Verifier          ")
    print("=========================================================")
    print("Demonstrate how a two-step self-verification pipeline")
    print("helps identify and eliminate factual hallucinations.")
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
    print("\nEnter a factual or historical query (e.g. 'Who invented the first computer mouse and when?').")
    query: str = input("Query (default: 'Who invented the first computer mouse and when?'): ").strip()
    if not query:
        query = "Who invented the first computer mouse and when?"
        print(f" -> Using default: '{query}'")

    # 3. Phase 1: Draft Generation
    print("\n[Phase 1] Querying model for direct baseline draft...")
    draft = ""
    try:
        draft_res = model.generate_content(
            f"Answer this query concisely: {query}",
            generation_config=genai.types.GenerationConfig(temperature=0.7)
        )
        draft = draft_res.text.strip()
        print("-" * 60)
        print("Draft Answer (Raw Output):")
        print("-" * 60)
        print(draft)
        print("-" * 60)
    except Exception as e:
        print(f"[Error] Failed to generate baseline draft: {e}")
        sys.exit(1)

    # 4. Phase 2: Self-Verification
    print("\n[Phase 2] Executing self-verification instructions on the draft...")
    verify_prompt = f"""Review the following draft answer to the query: "{query}"

Draft:
"{draft}"

Verify the claims in this draft. Break down the factual statements (names, dates, events, numbers) and check if they are correct. If any facts are wrong or missing, note them.
Format your response as:
1. Claims Extracted:
2. Verification of Claims:
3. Corrected Answer:
"""
    try:
        verify_res = model.generate_content(
            verify_prompt,
            generation_config=genai.types.GenerationConfig(temperature=0.0)
        )
        
        print("\n" + "=" * 60)
        print("                     VERIFICATION & CORRECTION")
        print("=" * 60)
        print(verify_res.text.strip())
        print("=" * 60)
        
        # Educational Tip
        print("\nEducational Insight:")
        print(" - Naive single-turn responses can include hallucinations (e.g. conflating dates)")
        print("   due to next-token probability mapping without checking external anchors.")
        print(" - Self-Correction (CoVe/Verification prompting) forces the model to dissect")
        print("   its draft, verify claim validity, and output a corrected, reliable text.")
        print("-" * 60)
        
    except Exception as e:
        print(f"[Error] Failed to execute verification stage: {e}")

if __name__ == '__main__':
    try:
        run_fact_verifier()
    except KeyboardInterrupt:
        print("\n\nSession interrupted. Exiting.")
        sys.exit(0)
