"""
Lesson 1: Interactive Token Calculator
This CLI script demonstrates tokenization mechanics using the Google GenAI SDK.
It shows character counts, word counts, token counts, and token-to-character
compression ratios for any user-provided string.
"""

import os
import sys
from typing import Optional
import google.generativeai as genai

def run_token_calculator() -> None:
    print("=========================================================")
    print("   Google Gemini API: Interactive Token Calculator       ")
    print("=========================================================")
    print("This utility helps you understand tokenization behavior,")
    print("including whitespace sensitivity and language inflation.")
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
    
    # Use standard lightweight model for token counting
    model_name: str = 'gemini-2.5-flash'
    try:
        model = genai.GenerativeModel(model_name)
    except Exception as e:
        print(f"[Error] Failed to initialize GenerativeModel '{model_name}': {e}")
        sys.exit(1)

    print(f"\n[+] Successfully connected to Google GenAI API ({model_name}).")
    print("Type a sentence or paragraph to calculate token stats.")
    print("Type 'exit' or press Enter without text to quit.\n")
    
    while True:
        try:
            text: str = input("Input Text > ").strip()
        except EOFError:
            break
            
        if not text or text.lower() == 'exit':
            print("\nExiting. Keep exploring tokenization!")
            break
            
        try:
            # Call Gemini token counting API
            response = model.count_tokens(text)
            token_count: int = response.total_tokens
            char_count: int = len(text)
            word_count: int = len(text.split())
            
            # Calculate compression ratio
            compression_ratio: float = char_count / token_count if token_count > 0 else 0.0
            
            print("-" * 57)
            print(f"  Character Count : {char_count}")
            print(f"  Word Count      : {word_count}")
            print(f"  Token Count     : {token_count}")
            print(f"  Compression Ratio (Chars/Token): {compression_ratio:.2f}")
            print("-" * 57)
            
            # Educational tips based on characteristics of input
            if any(ord(char) > 127 for char in text):
                print("Tip: Your text contains non-ASCII characters or emojis.")
                print("     Notice how the compression ratio is lower (fewer characters per token)")
                print("     due to byte representation inflation in standard vocabularies.")
            elif text.startswith(" ") or text.endswith(" "):
                print("Tip: Your text has leading/trailing whitespaces.")
                print("     Tokenizers are sensitive to whitespaces, which can change token IDs.")
            else:
                print("Tip: For standard English, 1 token is roughly 4 characters or 0.75 words.")
            print("-" * 57)
            
        except Exception as e:
            print(f"[API Error] Failed to retrieve token count: {e}")

if __name__ == '__main__':
    try:
        run_token_calculator()
    except KeyboardInterrupt:
        print("\n\nSession interrupted. Exiting.")
        sys.exit(0)
