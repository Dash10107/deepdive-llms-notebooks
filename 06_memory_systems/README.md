# 🧠 Lesson 6: Memory Systems

<p align="center"><img src="../assets/track2_memory.png" alt="Track 2: Memory & Search Space" width="100%" /></p>

<p align="center"><b>Jump to:</b> <a href="#-the-analogy-the-meeting-folder">Analogy</a> | <a href="#-deep-dive-theory">Theory</a> | <a href="#-memory-processing-pipeline">Pipeline</a> | <a href="#-step-by-step-notebook-walkthrough">Walkthrough</a> | <a href="#-interactive-cli-execution">CLI Run</a> | <a href="#-gotchas--developer-tips">Tips</a> | <a href="#-jargon-buster">Jargon Buster</a> | <a href="#-hands-on-challenges">Challenges</a></p>

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dash10107/deepdive-llms-notebooks/blob/main/06_memory_systems/Memory_Systems.ipynb)

LLMs are fundamentally **stateless**. They do not remember your name, your past queries, or what they generated five seconds ago. To build conversational chat interfaces (like ChatGPT), developers must build external memory architectures. In this lesson, we demystify how chatbot "memory" works and build a custom memory pipeline from scratch in Python.

---

## 💡 The Analogy: The Meeting Folder

Imagine you hire a brilliant consultant, but they have a rare condition: every time they leave the room, **their memory is completely wiped**.
- **Statelessness:** If you walk in and say *"Hi, I'm Daksh,"* they say hello. If you walk out and walk back in and say *"What's my name?"*, they look at you blankly.
- **Buffer Memory (The Transcript):** To fix this, you write down every line of the conversation on a notepad. Every time you enter the room, you hand the notepad to the consultant. They read it, catch up, and talk to you.
- **Memory Compression (The Summary):** Eventually, the notepad gets too long to read. Before entering, you summarize the first 10 pages into 1 paragraph, write it at the top, and tear away the old pages to save space.
- **Semantic Memory (The File Cabinet):** You store transcripts of past meetings in a cabinet. When you enter, you search the cabinet for documents matching your current topic, pull out only the relevant page, and hand it to the consultant.

---

## 📖 Deep-Dive Theory

### 1. The Stateless API
Web servers and LLM APIs (like Google Gemini or OpenAI GPT) do not hold session states. They process your prompt, return a response, and discard all variables. In chat apps, "memory" is simulated by resending the entire history of the conversation (formatted as a list of `system`, `user`, and `model` roles) with every new prompt.

### 2. Context Window Limitations
Because context windows have a token limit (e.g. 32k or 1M tokens), and APIs charge per token, you cannot feed an infinite chat transcript. Developers use these strategies:
- **Sliding Window:** Keep only the last $N$ messages, discarding the rest.
- **Conversation Summary:** Prompt the LLM to summarize history periodically, replacing old messages with a single summary block.
- **Vector Search (Semantic Memory):** Embed past conversation history, store it, and query it using vector similarity to retrieve only contextually matching history.

<details>
<summary>📋 Click to view memory state architecture details...</summary>

#### 📋 Memory State Architecture: Buffer vs. Compression
Here is how the compiled system prompt context is structured under different strategies:

**Strategy A: Sliding Window Buffer (Keeps last $N$ turns)**
```text
+-----------------------------------------------------------+
| System Instructions: "You are a friendly assistant..."    |
+-----------------------------------------------------------+
| [Turn t-3] User: "My dog's name is Rex."                   |
|            Model: "That's a nice name! What breed is he?" |
+-----------------------------------------------------------+
| [Turn t-2] User: "He's a Golden Retriever."               |
|            Model: "Golden Retrievers are so loyal."       |
+-----------------------------------------------------------+
| [Turn t-1] User: "I'm planning a hiking trip for him."    |
|            Model: "Fun! Make sure to bring extra water."  |
+-----------------------------------------------------------+
| [Current]  User: "What was my dog's name again?"          |
+-----------------------------------------------------------+
```
*Footprint:* Low latency, preserves verbatim phrasing, but token usage grows linearly. Facts beyond the window are permanently forgotten.

**Strategy B: Summary-Compressed Memory**
```text
+-----------------------------------------------------------+
| System Instructions: "You are a friendly assistant..."    |
+-----------------------------------------------------------+
| Background Context Summary:                               |
| "The user's dog is named Rex (a Golden Retriever). The    |
|  user is currently planning a hiking trip for their dog." |
+-----------------------------------------------------------+
| [Current]  User: "What was my dog's name again?"          |
+-----------------------------------------------------------+
```
*Footprint:* Highly token-efficient. Retains core timeline facts indefinitely, but introduces summarization latency and filters out minor details.
</details>

---

## 🗺️ Memory Processing Pipeline

This diagram shows how chat messages are processed to simulate memory:

```mermaid
graph TD
    %% Nodes
    Msg["New Message: 'Where did I say I live?'"]
    Vector["Generate Embedding Vector"]
    QueryCache["Query Past Conversation Cache"]
    Retrieve["Retrieve Close Embeddings (e.g., 'Daksh lives in Seattle')"]
    Recent["Get Last N Recent Messages (Buffer)"]
    Assemble["Assemble Prompt Context"]
    LLM["LLM Forward Pass"]
    Store["Store Q&A pair in Memory Cache"]

    %% Flow
    Msg --> Vector
    Vector --> QueryCache
    QueryCache --> Retrieve
    Msg --> Recent
    Retrieve --> Assemble
    Recent --> Assemble
    Assemble --> LLM
    LLM --> Store

    %% Styling
    classDef default fill:#1a1a2e,stroke:#3b5249,stroke-width:1px,color:#fff;
    class Msg fill:#112233,stroke:#00b4d8,stroke-width:2px;
    class Retrieve fill:#1b1a17,stroke:#f0a500,stroke-width:2px;
    class Store fill:#1e3d2f,stroke:#2a9d8f,stroke-width:2px;
```

---

## 💻 Step-by-Step Notebook Walkthrough

In [`Memory_Systems.ipynb`](./Memory_Systems.ipynb), we build and evaluate three memory architectures:

1. **Setup:** Configuring Gemini Flash and the `sentence-transformers` library.
2. **Experiment 1: Chat Buffer Simulation:** Writing a simple loop in Python that builds a chat payload. We observe how prompt token counts grow linearly with every turn.
3. **Experiment 2: Memory Summary Compression:** Implementing a threshold trigger. When the message log crosses 1,500 tokens, we prompt Gemini to generate a structural summary of the conversation history, purge the details, and prepended the summary.
4. **Experiment 3: Building a Python Vector Memory Database:** Writing a custom class in Python that embeds every message, calculates Cosine Similarity, retrieves the top 2 most relevant past turns, and merges them into the system prompt context.

---

## 🕹️ Interactive CLI Execution

<details>
<summary>💻 Click to view interactive CLI run output example...</summary>

To run the interactive memory chatbot agent CLI:
```bash
python 06_memory_systems/chat_memory_agent.py
```
This script runs a chat terminal session where you can converse with the model. It prints out visual logs indicating when the active log exceeds threshold limits and triggers dynamic context summarization to prune token limits.
</details>

---

## ⚠️ Gotchas & Developer Tips

> [!WARNING]
> **Summary Information Loss:** Summarizing conversation logs compresses tokens, but it destroys fine details. If the user mentioned their daughter's name 10 turns ago, a summary like *"User asked about travel plans"* will erase that detail, causing the chatbot to forget it.
>
> **The Context Budget Leak:** If you do not constrain your buffer size, a long chat session will become slow and highly expensive. Implement a sliding window threshold in production to enforce a token limit.
>
> **Embedding Recency Bias:** Vector similarity matches concepts, not timelines. If you query semantic memory, it might pull a message from 3 weeks ago instead of the message the user sent 20 seconds ago. Combine vector search with a buffer of the most recent turns.

---

## 📝 Jargon Buster

| Term | Simple Definition |
| :--- | :--- |
| **Statelessness** | A system architecture where no session information is retained between queries. |
| **Buffer Memory** | Keeping a sliding queue of the most recent messages in the active context window. |
| **Memory Compression** | Summarizing old chat blocks to free up context tokens. |
| **Semantic Memory** | Storing past interactions in a database to retrieve them based on meaning. |
| **Role Payloads** | Formatting prompts with roles (`user`, `model`, `system`) to show conversational turn history. |

---

## 🏋️ Hands-On Challenges

Try editing the accompanying Jupyter notebook or write code in [`chat_memory_agent.py`](./chat_memory_agent.py) to solve this challenge:
1. **FIFO Memory Eviction:** In [`chat_memory_agent.py`](./chat_memory_agent.py) or the notebook, write a python list manipulator that restricts message history to a maximum of 4 turns. When a 5th message is sent, evict the oldest turns (FIFO) and count the active token savings.

---

## ◀ Navigation

**◀ Previous Lesson: [05: Hallucinations in LLMs](../05_hallucinations/README.md) | Main Page: [Curriculum Portal](../README.md) | Next Lesson: [07: Embeddings & Semantic Space ▶](../07_embeddings_semantic_space/README.md)**
