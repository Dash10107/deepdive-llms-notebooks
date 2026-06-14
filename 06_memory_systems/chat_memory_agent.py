"""
Lesson 6: Interactive Chat Memory Agent
This CLI script demonstrates conversational memory management (sliding window summary).
To prevent token accumulation from overflowing context windows, it maintains a sliding
message log and summarizes historical context dynamically, feeding it back as system state.
"""

import os
import sys
from typing import List, Optional
import google.generativeai as genai

def run_chat_memory_agent() -> None:
    print("=========================================================")
    print("   Google Gemini API: Interactive Chat Memory Agent      ")
    print("=========================================================")
    print("Simulate conversational memory compression. Watch how")
    print("the script purges active message logs and stores a unified")
    print("context summary to stay under token limits.")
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

    print(f"\n[+] Chatbot initialized using {model_name}.")
    print("Type your messages below. Type 'exit' to quit.")
    print("Notice: Every 3 turns, history is compressed into a single summary paragraph.\n")
    
    chat_history: List[str] = []
    summary: str = ""
    turn_counter: int = 0
    
    while True:
        try:
            user_msg = input("\nYou > ").strip()
        except EOFError:
            break
            
        if not user_msg:
            continue
        if user_msg.lower() == 'exit':
            print("\nExiting. Memory logs deleted.")
            break
            
        turn_counter += 1
        chat_history.append(f"User: {user_msg}")
        
        # Assemble context-grounded prompt payload
        prompt = "You are a helpful, conversational learning assistant.\n"
        if summary:
            prompt += f"Background Context Summary (Past turns): {summary}\n\n"
        
        prompt += "Current chat segment:\n" + "\n".join(chat_history)
        prompt += "\nModel: "
        
        try:
            # Generate response
            response = model.generate_content(
                prompt,
                generation_config=genai.types.GenerationConfig(temperature=0.7)
            )
            reply = response.text.strip()
            print(f"Bot > {reply}")
            chat_history.append(f"Model: {reply}")
        except Exception as e:
            print(f"[API Error] Failed to generate reply: {e}")
            continue
            
        # Trigger Compression if turn threshold is met
        if turn_counter >= 3:
            print("\n" + "-" * 57)
            print(" [Memory Manager] Triggering Context Summary Compression...")
            print("-" * 57)
            
            compression_prompt = (
                f"Extract and summarize the core user preferences, facts, and timeline "
                f"from the following transcript. Keep it to one short paragraph.\n\n"
                f"Transcript:\n" + "\n".join(chat_history) + "\n\nSummary:"
            )
            
            try:
                comp_response = model.generate_content(
                    compression_prompt,
                    generation_config=genai.types.GenerationConfig(temperature=0.0)
                )
                summary = comp_response.text.strip()
                print(f" [+] Unified Summary Stored: '{summary}'")
                
                # Clear active message log to prune token usage
                chat_history = []
                turn_counter = 0
                print(" [+] Chat transcript buffer purged to save token slots.")
                print("-" * 57)
            except Exception as e:
                print(f" [Memory Manager Error] Failed to compress conversation: {e}")
                print("-" * 57)

if __name__ == '__main__':
    try:
        run_chat_memory_agent()
    except KeyboardInterrupt:
        print("\n\nSession interrupted. Exiting.")
        sys.exit(0)
