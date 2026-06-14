"""
Lesson 3: Interactive Sentiment Classifier
This CLI script demonstrates the performance and structure differences between 
Zero-Shot and Few-Shot prompting patterns. It takes a user review, runs both prompt 
types through the Google GenAI SDK, and prints the outputs side-by-side.
"""

import os
import sys
from typing import Optional
import google.generativeai as genai

def run_sentiment_classifier() -> None:
    print("=========================================================")
    print("   Google Gemini API: Interactive Sentiment Classifier   ")
    print("=========================================================")
    print("Compare Zero-Shot Prompting vs. Few-Shot In-Context")
    print("Learning to observe formatting stability and confidence.")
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
    print("\nEnter a product or service review to classify (e.g. 'The screen is beautiful, but it runs hot').")
    review: str = input("Review (default: 'The camera takes great photos, but the battery dies in 2 hours.'): ").strip()
    if not review:
        review = "The camera takes great photos, but the battery dies in 2 hours."
        print(f" -> Using default: '{review}'")

    # Construct Prompts
    # A. Zero-shot prompt
    zero_shot_prompt = (
        f"Classify the sentiment of this review as POSITIVE, NEGATIVE, or NEUTRAL. "
        f"Provide a brief one-sentence reason.\n"
        f"Review: '{review}'"
    )
    
    # B. Few-shot prompt with strict formatting template
    few_shot_prompt = f"""Classify the sentiment of the reviews. Follow the formatting of the examples exactly, including the confidence score out of 10.

Example 1: "I love this headset, the sound is incredible!" -> POSITIVE (Confidence: 10/10)
Example 2: "Complete waste of money." -> NEGATIVE (Confidence: 10/10)
Example 3: "It works okay, nothing special." -> NEUTRAL (Confidence: 8/10)

Review: "{review}" -> """

    print("\n[~] Running Zero-Shot Classification...")
    zero_shot_output = ""
    try:
        zero_res = model.generate_content(
            zero_shot_prompt,
            generation_config=genai.types.GenerationConfig(temperature=0.0)
        )
        zero_shot_output = zero_res.text.strip()
    except Exception as e:
        zero_shot_output = f"Error: {e}"
        
    print("[~] Running Few-Shot Classification (with structured format constraints)...")
    few_shot_output = ""
    try:
        few_res = model.generate_content(
            few_shot_prompt,
            generation_config=genai.types.GenerationConfig(temperature=0.0)
        )
        few_shot_output = few_res.text.strip()
    except Exception as e:
        few_shot_output = f"Error: {e}"

    # Output Results
    print("\n" + "=" * 60)
    print("                     SENTIMENT COMPARISON")
    print("=" * 60)
    print("Zero-Shot Prompt:")
    print('"""Classify the sentiment ... Provide a brief one-sentence reason."""')
    print("-" * 60)
    print(f"Response: {zero_shot_output}")
    print("=" * 60)
    print("Few-Shot Prompt (In-Context Examples):")
    print('"""Example 1 -> POSITIVE (Confidence: 10/10) ... """')
    print("-" * 60)
    print(f"Response: {few_shot_output}")
    print("=" * 60)
    
    # Educational Tip
    print("\nEducational Insight:")
    print(" - Zero-Shot is fast and simple but can lead to verbose, unformatted responses.")
    print(" - Few-Shot enforces strict structure, formatting templates, and confidence metrics")
    print("   without fine-tuning the model weights. Perfect for downstream parsing pipelines!")
    print("-" * 60)

if __name__ == '__main__':
    try:
        run_sentiment_classifier()
    except KeyboardInterrupt:
        print("\n\nSession interrupted. Exiting.")
        sys.exit(0)
