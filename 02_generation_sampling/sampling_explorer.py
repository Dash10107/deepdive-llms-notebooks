"""
Lesson 2: Interactive Sampling Explorer
This CLI script demonstrates LLM text generation and sampling configurations using
the Google GenAI SDK. Learners can customize 'temperature' and 'top_p' parameters
to observe how they affect the creativity, variety, or predictability of outputs.
"""

import os
import sys
from typing import Optional
import google.generativeai as genai

def run_sampling_explorer() -> None:
    print("=========================================================")
    print("   Google Gemini API: Interactive Sampling Explorer     ")
    print("=========================================================")
    print("Explore the mathematical influence of temperature and")
    print("top_p sampling parameters on the model's text generation.")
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
    
    # 2. Get User Inputs
    print("\nStep 1: Enter your creative writing prompt.")
    prompt: str = input("Prompt (default: 'Write a one-sentence story about a lonely robot'): ").strip()
    if not prompt:
        prompt = "Write a one-sentence story about a lonely robot on Mars."
        print(f" -> Using default prompt: '{prompt}'")
        
    print("\nStep 2: Set Temperature (0.0 to 2.0).")
    print("  - Low (e.g., 0.0 - 0.2): Predictable, repetitive, factual.")
    print("  - High (e.g., 1.0 - 1.5): Creative, diverse, potentially nonsensical.")
    temp_input = input("Temperature (default: 0.7): ").strip()
    try:
        temperature = float(temp_input) if temp_input else 0.7
        if not (0.0 <= temperature <= 2.0):
            print(" -> Out of standard range [0.0 - 2.0]. Clipping to range bounds.")
            temperature = max(0.0, min(temperature, 2.0))
    except ValueError:
        temperature = 0.7
        print(" -> Invalid number format. Using default: 0.7")
        
    print("\nStep 3: Set Top-P (Nucleus Sampling, 0.0 to 1.0).")
    print("  - Restricts selection to the smallest set of tokens whose cumulative probability >= P.")
    top_p_input = input("Top-P (default: 0.9): ").strip()
    try:
        top_p = float(top_p_input) if top_p_input else 0.9
        if not (0.0 <= top_p <= 1.0):
            print(" -> Out of range [0.0 - 1.0]. Clipping to range bounds.")
            top_p = max(0.0, min(top_p, 1.0))
    except ValueError:
        top_p = 0.9
        print(" -> Invalid number format. Using default: 0.9")

    # 3. Configure and Call API
    print(f"\n[~] Contacting Gemini API with parameters: Temp={temperature}, Top-P={top_p}...")
    
    config = genai.types.GenerationConfig(
        temperature=temperature,
        top_p=top_p
    )
    
    try:
        response = model.generate_content(prompt, generation_config=config)
        
        print("\n" + "=" * 60)
        print("                        GENERATED OUTPUT")
        print("-" * 60)
        print(response.text.strip())
        print("=" * 60)
        
        # Educational breakdown
        print("\nParameter Breakdown & Insight:")
        if temperature == 0.0:
            print(" - Temperature is 0.0. The model is behaving deterministically (greedy decoding).")
            print("   It will select the exact same token sequence on every identical request.")
        elif temperature > 1.0:
            print(f" - High Temperature ({temperature}) scales the logit scores flatly.")
            print("   This makes lower-probability tokens significantly more likely to be chosen,")
            print("   resulting in more creative or surprising phrasing.")
        else:
            print(f" - Standard Temperature ({temperature}) balances flow, safety, and creativity.")
            
        print(f" - Top-P is {top_p}. The model dynamically limits candidate tokens to the cumulative")
        print(f"   top {top_p * 100:.0f}% of the probability distribution, avoiding trailing 'long-tail' gibberish.")
        print("-" * 60)

    except Exception as e:
        print(f"[API Error] Failed to generate content: {e}")

if __name__ == '__main__':
    try:
        run_sampling_explorer()
    except KeyboardInterrupt:
        print("\n\nSession interrupted. Exiting.")
        sys.exit(0)
