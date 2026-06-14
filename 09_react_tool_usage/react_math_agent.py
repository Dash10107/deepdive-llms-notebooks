"""
Lesson 9: Interactive ReAct Math Agent
This CLI script demonstrates a complete ReAct (Reasoning and Acting) execution loop.
It receives a math puzzle, formats a prompting template that explains tool calling schemas
(Thought, Action, Observation, Final Answer), parses tool calls in Python, executes a safe
local calculator tool, feeds results back to Gemini, and iterates until the goal is achieved.
"""

import os
import sys
import re
from typing import Optional
import google.generativeai as genai

def calculate(expression: str) -> str:
    """Safe calculator tool that allows only numbers and basic operators."""
    # Sanitize: allow only digits, spaces, decimal points, parentheses, and arithmetic operators
    sanitized = re.sub(r'[^0-9+\-*/().\s]', '', expression)
    if not sanitized.strip():
        return "Error: Empty expression or invalid characters."
    try:
        # Evaluate mathematical expressions in a restricted namespace
        result = eval(sanitized, {"__builtins__": None}, {})
        return str(result)
    except Exception as e:
        return f"Error evaluating expression: {e}"

def run_react_math_agent() -> None:
    print("=========================================================")
    print("   Google Gemini API: Interactive ReAct Math Agent       ")
    print("=========================================================")
    print("Watch the Thought -> Action -> Observation agent loop in")
    print("action. The model calls a local python calculator tool to")
    print("solve complex, multi-step math word puzzles.")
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
    
    # Use standard instruct model for loop reasoning
    model_name: str = 'gemini-2.5-flash'
    try:
        model = genai.GenerativeModel(model_name)
    except Exception as e:
        print(f"[Error] Failed to initialize GenerativeModel '{model_name}': {e}")
        sys.exit(1)

    print(f"\n[+] Agent initialized successfully using '{model_name}'.")
    
    # 2. Get User Input
    print("\nEnter a multi-step math query.")
    query: str = input("Query (default: 'What is 1542 multiplied by 82 then add 451?'): ").strip()
    if not query:
        query = "What is 1542 multiplied by 82 then add 451?"
        print(f" -> Using default: '{query}'")

    # 3. System Rules defining the ReAct Schema
    system_rules = (
        "You are a mathematical ReAct agent. You solve math word puzzles by calling a calculator tool.\n"
        "You must solve the problem step-by-step using this loop structure:\n\n"
        "Thought: Write what you need to calculate.\n"
        "Action: calculate(expression)\n"
        "Observation: (Wait for tool response)\n\n"
        "Once you know the final answer, output:\n"
        "Final Answer: [Your final calculation outcome]\n\n"
        "Available Tools:\n"
        " - calculate(expression): Evaluates basic math expressions (e.g. calculate(15 * (12 + 4))). Only inputs numbers and operators.\n\n"
        "Example:\n"
        "User: What is 15 multiplied by the sum of 12 and 4?\n"
        "Thought: I need to calculate 12 + 4 first, then multiply the result by 15.\n"
        "Action: calculate(15 * (12 + 4))\n"
        "Observation: 240\n"
        "Thought: I have the result. The final answer is 240.\n"
        "Final Answer: 240\n"
    )
    
    chat_transcript = f"{system_rules}\nUser: {query}"
    
    print("\n[~] Starting ReAct Agent execution loop...")
    max_steps: int = 5
    step: int = 0
    
    while step < max_steps:
        step += 1
        print(f"\n--- [Cycle {step}] Querying Agent Model ---")
        try:
            # We set temperature=0.0 for deterministic agent execution paths
            response = model.generate_content(
                chat_transcript,
                generation_config=genai.types.GenerationConfig(temperature=0.0)
            )
            output = response.text.strip()
            print(output)
            
            # Record current output in transcript
            chat_transcript += f"\n{output}"
            
            # Check if final answer has been generated
            if "Final Answer:" in output:
                print(f"\n[+] Success: ReAct agent solved the query in {step} cycle(s)!")
                break
                
            # Parse for tool call: calculate(...)
            match = re.search(r'Action:\s*calculate\(([^)]+)\)', output)
            if match:
                expr = match.group(1).strip()
                print(f"\n[Tool Execution] Running local python calculator tool for: '{expr}'")
                obs = calculate(expr)
                print(f"[Tool Observation] Result: {obs}")
                
                # Append tool output to chat transcript
                chat_transcript += f"\nObservation: {obs}"
            else:
                # Fallback if model fails to output a tool action or final answer
                print("\n[Warning] Agent did not output a valid tool format. Requesting alignment...")
                chat_transcript += "\nSystem Instructions: You must output a valid Action: calculate(...) or Final Answer: ..."
                
        except Exception as e:
            print(f"\n[API Error] Loop failed during API generation: {e}")
            break
            
    if step >= max_steps:
        print(f"\n[-] Agent stopped: Reached maximum safety iteration limit of {max_steps} steps.")

if __name__ == '__main__':
    try:
        run_react_math_agent()
    except KeyboardInterrupt:
        print("\n\nSession interrupted. Exiting.")
        sys.exit(0)
