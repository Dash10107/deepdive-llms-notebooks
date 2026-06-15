# 🔍 Lesson 8: Retrieval Augmented Generation (RAG)

<p align="center"><img src="../assets/track2_memory.png" alt="Track 2: Memory & Search Space" width="100%" /></p>

<p align="center"><b>Jump to:</b> <a href="#-the-analogy-open-book-vs-closed-book-exams">Analogy</a> | <a href="#-deep-dive-theory">Theory</a> | <a href="#-ingestion--querying-architecture">Architecture</a> | <a href="#-step-by-step-notebook-walkthrough">Walkthrough</a> | <a href="#-interactive-cli-execution">CLI Run</a> | <a href="#-gotchas--developer-tips">Tips</a> | <a href="#-jargon-buster">Jargon Buster</a> | <a href="#-hands-on-challenges">Challenges</a></p>

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dash10107/deepdive-llms-notebooks/blob/main/08_retrieval_augmented_generation/Retrieval_Augmented_Generation.ipynb)

LLMs are frozen in time; their training data has a cutoff date, and they cannot access private, internal enterprise documents. **Retrieval Augmented Generation (RAG)** fixes this by retrieving relevant text passages from a database and inserting them directly into the prompt context before sending the request to the LLM. In this lesson, we build a complete RAG system from scratch in pure Python.

---

## 💡 The Analogy: Open-Book vs. Closed-Book Exams

Imagine you are taking a college biology exam.
- **Closed-Book Exam (Parametric Memory):** You sit at the desk and try to remember what you studied 6 months ago. If you forgot a specific enzyme name, you might guess or make up a word that sounds scientific. This is an LLM hallucinating.
- **Open-Book Exam (RAG):** You are handed a binder containing all biology textbooks. Before answering a question about an enzyme, you look up the word in the binder's index, turn to page 214, read the exact passage, and write down a verified, correct answer. 

---

## 📖 Deep-Dive Theory

RAG splits processing into two distinct cycles:

### Cycle 1: Ingestion (Offline)
1. **Document Loading:** Parsing text from PDFs, HTML pages, or text files.
2. **Chunking:** Slicing long documents into smaller segments (e.g. 500 characters) to ensure that the retrieved context is focused and fits within the model's context window.
3. **Embedding:** Encoding each chunk using an embedding model (Lesson 7) to generate vector coordinates.
4. **Vector Storage:** Storing the text chunks alongside their vector coordinates in an index.

### Cycle 2: Querying (Online)
1. **Search:** The user submits a query. We embed the query using the same model.
2. **Retrieval:** We run Cosine Similarity against our vector index to find the top $K$ closest text chunks.
3. **Synthesis:** We bundle the retrieved text chunks (the "context") together with the user's original query into a template prompt and send it to the LLM. The LLM summarizes and explains the answer based *only* on the provided context.

<details>
<summary>⚖️ Click to view chunk size vs. search precision trade-offs...</summary>

#### ⚖️ Chunk Size vs. Search Precision Trade-Offs
Choosing the appropriate text chunk size ($C$) and chunk overlap ($O$) represents a major engineering choice:

| Chanking Dimension | Small Chunk Size (e.g., $100$ characters) | Large Chunk Size (e.g., $1000$ characters) |
| :--- | :--- | :--- |
| **Semantic Focusedness** | **High:** Chunks capture a single, specific concept. Very high search relevance metrics. | **Low:** Chunks cover multiple topics. Embedding vector represents a diluted average meaning. |
| **Context Richness** | **Low:** LLM receives disjointed sentences. May lack critical definitions or caveats. | **High:** LLM receives the full surrounding context, leading to comprehensive, factual syntheses. |
| **Token Budget & Cost** | **Efficient:** Fits easily into context windows. Low API consumption and latency. | **Heavy:** Consumes token limits rapidly. High API costs and generation latency. |

We model this mathematically using a **sliding window chunker**:
$$C_{i} = \text{Text}[i \times (C - O) : i \times (C - O) + C]$$
Where $C - O$ determines the step stride. A common industry starting baseline is a chunk size $C = 500$ characters with an overlap $O = 100$ characters to prevent splitting sentence boundaries.
</details>

---

## 🗺️ Ingestion & Querying Architecture

```mermaid
graph TD
    %% Ingestion Cycle
    subgraph "Cycle 1: Ingestion"
        A["PDF / Source Doc"] --> B["Text Chunking: 500 char blocks"]
        B --> C["Sentence-Transformer Embedding"]
        C --> D[("Vector Store Index: Dict of text/vector pairs")]
    end

    %% Querying Cycle
    subgraph "Cycle 2: Querying"
        E["User Query: 'How do I run X?'"] --> F["Embed Query"]
        F --> G["Cosine Similarity Query"]
        D --> G
        G --> H["Retrieve Top-K Text Chunks"]
        H --> I["Template Prompt: 'Answer query using context...'"]
        E --> I
        I --> J["Send to Gemini API"]
        J --> K["Grounded Output Answer"]
    end

    %% Styling
    classDef default fill:#1a1a2e,stroke:#3b5249,stroke-width:1px,color:#fff;
    class D fill:#162447,stroke:#0f4c75,stroke-width:2px;
    class K fill:#1e3d2f,stroke:#2a9d8f,stroke-width:2px;
```

---

## 💻 Step-by-Step Notebook Walkthrough

In [`Retrieval_Augmented_Generation.ipynb`](./Retrieval_Augmented_Generation.ipynb), we build a RAG pipeline from scratch without high-level wrappers:

1. **Setup:** Configuring Gemini Flash and SentenceTransformers.
2. **Experiment 1: Baseline Querying (Zero Context):** Asking Gemini a question about a fictitious custom employee policy document (e.g., *"What is the policy for borrowing company bicycles?"*). The model confesses it does not know.
3. **Experiment 2: Coding Ingestion:** Creating a document parser in Python. We chunk a sample employee handbook document, embed the chunks, and save them in a local lookup dictionary.
4. **Experiment 3: Coding Retrieval:** Writing a query function that calculates cosine similarities across the database, sorts the chunks, and returns the top 2 matching blocks.
5. **Experiment 4: Prompt Context Synthesis:** Formatting the final prompt and sending it to Gemini. We observe the model generate a correct, sourced answer.

---

## 🕹️ Interactive CLI Execution

<details>
<summary>💻 Click to view interactive CLI run output example...</summary>

To run the interactive RAG assistant CLI locally:
```bash
python 08_retrieval_augmented_generation/rag_assistant.py
```
This utility loads the employee handbook text file, builds a local semantic database using SentenceTransformers, and runs user queries through a retrieval-synthesis loop using Gemini.
</details>

---

## ⚠️ Gotchas & Developer Tips

> [!WARNING]
> **Garbage In, Garbage Out (Chunking Errors):** If your chunking strategy splits a sentence in half, the meaning is lost. For example, if chunk 1 says: *"Sales team members get a 10% bonus"* and chunk 2 says: *"if they hit target X,"* retrieval might fetch chunk 1 without chunk 2, causing the LLM to provide false advice. Use **chunk overlap** (e.g., 500 characters with 100 characters overlap) to preserve context boundaries.
>
> **Retrieval Pollution:** If you set $K$ too high (retrieving 10 chunks instead of 2), you will fill the context window with irrelevant noise, increasing API costs and causing the model to struggle to find the correct answer in the clutter.
>
> **Vector Search is Blind to Keywords:** Vector similarity matches meaning, but can fail on exact keyword match terms (like part numbers, product SKUs, or names). In production, use **Hybrid Search**—combining vector search with BM25 keyword matching.

---

## 📝 Jargon Buster

| Term | Simple Definition |
| :--- | :--- |
| **Ingestion** | The process of loading, parsing, chunking, and index-saving documents. |
| **Chunking** | Slicing long texts into small segments to fit context dimensions. |
| **Vector Store** | A database optimized for storing and querying vector embeddings. |
| **Context Stuffing** | Inserting retrieved text documents directly into the prompt to guide the LLM. |
| **Groundedness** | Measuring if the model's answer is supported by the context, rather than fabricated. |

---

## 🏋️ Hands-On Challenges

Try editing the accompanying Jupyter notebook or write code in [`rag_assistant.py`](./rag_assistant.py) to solve this challenge:
1. **Hybrid Keyword Booster:** Update [`rag_assistant.py`](./rag_assistant.py) to run a hybrid search. Combine the Cosine Similarity vector score with a simple keyword term-frequency score (e.g. counting how many words in the query match words in the text chunk). Check if this improves retrieval for specific numbers and product codes (like `lock combination code 1082`).

---

## ◀ Navigation

**◀ Previous Lesson: [07: Embeddings & Semantic Space](../07_embeddings_semantic_space/README.md) | Main Page: [Curriculum Portal](../README.md) | Next Lesson: [09: ReAct & Tool Usage ▶](../09_react_tool_usage/README.md)**
