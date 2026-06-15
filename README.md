<p align="center">
  <img src="./assets/banner.png" alt="Understanding LLMs Header Banner" width="100%" />
</p>

<p align="center">
  <a href="./LICENSE"><img src="https://img.shields.io/github/license/Dash10107/deepdive-llms-notebooks?style=flat-round&color=blue" alt="License MIT" /></a>
  <img src="https://img.shields.io/badge/python-3.9%20%7C%203.10%20%7C%203.11-brightgreen?style=flat-round" alt="Python Versions" />
  <a href="https://github.com/Dash10107/deepdive-llms-notebooks/issues"><img src="https://img.shields.io/github/issues/Dash10107/deepdive-llms-notebooks?style=flat-round&color=orange" alt="GitHub Issues" /></a>
  <a href="./CONTRIBUTING.md"><img src="https://img.shields.io/badge/PRs-welcome-cyan.svg?style=flat-round" alt="PRs Welcome" /></a>
  <a href="https://github.com/codespaces/new?hide_repo_select=true&ref=main&repo=Dash10107/deepdive-llms-notebooks"><img src="https://img.shields.io/badge/Codespaces-Open-blue?logo=github&style=flat-round" alt="Open in GitHub Codespaces" /></a>
</p>

---

## 🧠 The "Zero-Handwaving" Philosophy
Most tutorials teach you how to call high-level frameworks (like LangChain, LlamaIndex, or AutoGen). While convenient, these libraries hide the underlying mechanics. When the model fails, hallucinates, or leaks tokens, you are left diagnosing a black box.

**This course takes a different approach: zero hand-waving, pure understanding.**

We implement LLM components, conversational memory summarization, semantic search indices, and autonomous agent loops in **raw Python, basic mathematical equations, and standard SDKs**. By writing these mechanics ourselves, we gain an intuitive, production-level understanding of how Large Language Models actually process, generate, and evaluate text.

---

## 🚀 Course Highlights

| 🐍 Zero-Handwaving Code | 🗺️ Interactive Pipelines |
| :--- | :--- |
| Implement memory summarization, agent loops, RAG context search, and BLEU scoring in raw Python using standard SDKs, avoiding complex wrappers. | Study detailed, quoted Mermaid flowcharts mapping token paths, sampling parameters, ReAct cycles, and reasoning tree lookups. |

| 🕹️ Terminal-Ready CLIs | 🧮 Theoretical Foundation |
| :--- | :--- |
| Run topic-specific command-line utilities (like token calculators and RAG assistants) locally, bypassing notebook overheads. | Connect code structures directly to core equations (including Softmax logit scaling, Cosine Similarity vectors, and BLEU brevity penalties). |

---

## 🧮 The Code-to-Math Bridge

We bridge the gap between academic theory and software engineering. For instance, in **Lesson 2 (Sampling)**, we map the logit-scaling formula directly to simple NumPy calculations:

#### The Mathematical Formula:
$$P(t_i) = \frac{e^{z_i / T}}{\sum_j e^{z_j / T}}$$

#### The Pure Python Implementation:
```python
# Apply Temperature scaling (T) to logits, then convert via Softmax
scaled_logits = logits / temperature
exponentials = np.exp(scaled_logits)
probabilities = exponentials / np.sum(exponentials)
```

---

## 📚 Study & Reference Resources
To support your learning, we have created several centralized reference guides:
- 📖 **[Centralized Global Glossary](./GLOSSARY.md)**: A reference dictionary of 30+ core LLM terms (logits, BPE, semantic space, Cosine Similarity, etc.) cross-referenced to their respective modules.
- ❓ **[Troubleshooting & FAQ](./FAQ.md)**: Easy fixes for common notebook blockers, such as Colab secrets access, Hugging Face auth tokens, and API rate limits (HTTP 429).
- 🚀 **[Advanced Learning Roadmap](./NEXT_STEPS.md)**: Your next-step guide detailing advanced domains (Parameter-Efficient Fine-Tuning PEFT/LoRA, model quantization GGUF/AWQ, local serving with Ollama/vLLM, and Multi-Agent structures).

---

## 🗺️ Visual Learning Journey

The curriculum is structured into three progressive tracks to guide your learning:

```mermaid
flowchart TD
    %% Define Nodes
    subgraph "Track 1: Foundational Mechanics"
        L1["🔤 Lesson 1: Tokenization<br/>(BPE & Vocabulary Spaces)"]
        L2["📊 Lesson 2: Generation & Sampling<br/>(Temperature & Softmax)"]
        L3["💬 Lesson 3: Prompting Patterns<br/>(Few-Shot Conditioning)"]
        L4["🧩 Lesson 4: Reasoning Techniques<br/>(CoT, Voting, & Trees)"]
        L5["🌀 Lesson 5: Hallucinations<br/>(Self-Verification Loops)"]
    end

    subgraph "Track 2: Memory & Search Space"
        L6["🧠 Lesson 6: Memory Systems<br/>(Sliding Buffers & Compression)"]
        L7["🔗 Lesson 7: Embeddings<br/>(High-Dimensional Space)"]
        L8["🔍 Lesson 8: RAG Systems<br/>(Chunking & Prompt Stuffing)"]
    end

    subgraph "Track 3: Production Agents & Evaluation"
        L9["⚡ Lesson 9: ReAct Agent Loop<br/>(Tool Schemas & Iteration)"]
        L10["📏 Lesson 10: Evaluation<br/>(BLEU, ROUGE, & Judges)"]
    end

    %% Define Flows
    L1 --> L2 --> L3 --> L4 --> L5
    L5 --> L6
    L6 --> L8
    L7 --> L8
    L8 --> L9 --> L10

    %% Styling
    classDef default fill:#1a1a2e,stroke:#3b5249,stroke-width:1px,color:#fff;
    classDef track1 fill:#112233,stroke:#00b4d8,stroke-width:1.5px,color:#fff;
    classDef track2 fill:#1b1a17,stroke:#f0a500,stroke-width:1.5px,color:#fff;
    classDef track3 fill:#1e3d2f,stroke:#2a9d8f,stroke-width:1.5px,color:#fff;

    class L1,L2,L3,L4,L5 track1;
    class L6,L7,L8 track2;
    class L9,L10 track3;
```

---

## 📚 Course Curriculum Details

Each directory contains a detailed markdown **Theory & Architecture Guide** (explaining the background concepts and pipeline shapes) and an **Interactive Jupyter Notebook** containing hands-on Python exercises.

| Module | Topic / Lesson | Core Skills Learned | Primary Models & SDKs | Launch Notebook |
| :---: | :--- | :--- | :--- | :---: |
| **01** | [🔤 Tokenization](./01_tokenization/README.md) | Byte-Pair Encoding (BPE), language token cost inflation, special characters footprint | `google-genai` (Gemini 2.5 Flash) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dash10107/deepdive-llms-notebooks/blob/main/01_tokenization/Tokenization_In_LLMs.ipynb) |
| **02** | [📊 Generation & Sampling](./02_generation_sampling/README.md) | Temperature logit scaling, Softmax calculations, Top-K/Top-P parameters | `google-genai` (Gemini 2.5 Flash) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dash10107/deepdive-llms-notebooks/blob/main/02_generation_sampling/Generation_&_Sampling_Behaviour.ipynb) |
| **03** | [💬 Prompting Patterns](./03_prompting_patterns/README.md) | In-Context Learning (ICL), Few-Shot examples formatting, delimiter isolation | `google-genai` (Gemini 2.5 Flash) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dash10107/deepdive-llms-notebooks/blob/main/03_prompting_patterns/Prompting_Patterns.ipynb) |
| **04** | [🧩 Reasoning Techniques](./04_reasoning_techniques/README.md) | Chain of Thought (CoT), Self-Consistency voting, Tree of Thoughts (ToT) states | `google-genai` (Gemini 2.5 Flash) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dash10107/deepdive-llms-notebooks/blob/main/04_reasoning_techniques/Reasoning_Techniques_In_LLMs.ipynb) |
| **05** | [🌀 Hallucinations](./05_hallucinations/README.md) | Hallucination root causes, self-verification query loops, confidence metrics | `google-genai` (Gemini 2.5 Flash) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dash10107/deepdive-llms-notebooks/blob/main/05_hallucinations/Hallucinations_in_LLMs.ipynb) |
| **06** | [🧠 Memory Systems](./06_memory_systems/README.md) | Chat buffers state management, periodic summary compression, semantic database | Gemini 2.5 + `sentence-transformers` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dash10107/deepdive-llms-notebooks/blob/main/06_memory_systems/Memory_Systems.ipynb) |
| **07** | [🔗 Embeddings](./07_embeddings_semantic_space/README.md) | Dense vectors, high-dimensional spaces, Cosine Similarity math, PCA clustering | `sentence-transformers` (MiniLM) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dash10107/deepdive-llms-notebooks/blob/main/07_embeddings_semantic_space/Embeddings_And_Semantic_Space.ipynb) |
| **08** | [🔍 RAG Systems](./08_retrieval_augmented_generation/README.md) | PDF parsing, chunking size/overlap, vector indexing, contextual query synthesis | Gemini 2.5 + `sentence-transformers` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dash10107/deepdive-llms-notebooks/blob/main/08_retrieval_augmented_generation/Retrieval_Augmented_Generation.ipynb) |
| **09** | [⚡ ReAct Agent Loop](./09_react_tool_usage/README.md) | Autonomous agents, Thought-Action-Observation loops, JSON function schemas | HuggingFace APIs (GLM-4.7-Flash) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dash10107/deepdive-llms-notebooks/blob/main/09_react_tool_usage/reAct_&_Tools_Usage_in_LLMs.ipynb) |
| **10** | [📏 Evaluation](./10_evaluation_benchmarking/README.md) | BLEU n-gram precision, ROUGE n-gram recall, LLM-as-a-Judge, interactive UI | HuggingFace models & metrics | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dash10107/deepdive-llms-notebooks/blob/main/10_evaluation_benchmarking/Evaluation_&_Benchmarking_for_LLMs.ipynb) |

---

## 🛠️ Quick-Start Onboarding

To find the ideal studying setup, follow this decision tree pathway:

```mermaid
graph TD
    Start["Start: Choose Study Environment"] --> Choice1{"Do you want to run code in the cloud?"}
    Choice1 -->|Yes| Choice2{"Do you want a full IDE workspace?"}
    Choice2 -->|Yes| Codespaces["Option B: GitHub Codespaces (One-Click IDE)"]
    Choice2 -->|No| Colab["Option A: Google Colab (Zero-Config Notebook)"]
    
    Choice1 -->|No| Local["Option C: Local Virtual Environment (Full GPU Run)"]
    
    style Start fill:#112233,stroke:#00b4d8,stroke-width:2px,color:#fff
    style Codespaces fill:#1e3d2f,stroke:#2a9d8f,stroke-width:2px,color:#fff
    style Colab fill:#1b1a17,stroke:#f0a500,stroke-width:2px,color:#fff
    style Local fill:#4a1c1c,stroke:#e63946,stroke-width:2px,color:#fff
```

---

### Option A: Google Colab (Zero-Configuration Cloud Run)
1. Click the **Launch Notebook** button in the curriculum table for any lesson.
2. Go to the 🔑 **Secrets** panel on Colab's left-hand sidebar.
3. Save your API credentials (see Key List below).
4. Run all cells in order.

### Option B: GitHub Codespaces (One-Click Cloud IDE)
1. Click the **Codespaces** badge at the top of the README.
2. A pre-configured VS Code workspace will open in your browser. All OS dependencies, Python environments, and Jupyter extensions are pre-configured.

### Option C: Local Virtual Environment
Ensure you have Python 3.9+ installed, then run:
```bash
# Clone the repository
git clone https://github.com/Dash10107/deepdive-llms-notebooks.git
cd deepdive-llms-notebooks

# Create and activate a virtual environment
python -m venv venv
# On Windows:
.\venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

# Install required packages
pip install google-generativeai huggingface_hub sentence-transformers jupyter ipykernel scikit-learn matplotlib numpy
```

---

## 🔑 Credentials Configuration

To run the experiments, you need access to these free API keys:
- **`GOOGLE_API_KEY`**: Get a free key at [Google AI Studio](https://aistudio.google.com/). Used for Gemini-based experiments (Lessons 1–6, 8).
- **`HF_TOKEN`**: Get a free token at [Hugging Face](https://huggingface.co/) under Account Settings $\to$ Access Tokens. Used for open-source model evaluations and agent APIs (Lessons 6–10).

---

## 📝 LLM Developer Jargon Cheat Sheet

A quick-reference guide to the technical terms you will master during this course:

| Term | What It Actually Means |
| :--- | :--- |
| **Logits** | The raw, unnormalized scores calculated by the model's output layers. |
| **Softmax** | A mathematical function that converts logits into percentages summing to 1. |
| **BPE** | Byte Pair Encoding; a compression method used to compile a model's token vocabulary. |
| **In-Context Learning** | Modifying model behavior using prompt instructions and examples without retraining. |
| **Chain of Thought** | Forcing the model to output intermediate reasoning steps to boost math/logic accuracy. |
| **Statelessness** | The architecture where APIs do not save variables or conversational histories between calls. |
| **Cosine Similarity** | The math metric calculating the angle between two vectors to determine semantic closeness. |
| **Groundedness** | Measuring if the model's output matches and is supported strictly by provided context. |
| **ReAct Loop** | Thought $\to$ Action $\to$ Observation; the loop that lets agents use external tools recursively. |
| **BLEU & ROUGE** | N-gram metrics measuring matching word Precision (BLEU) and Recall (ROUGE). |

---

## ⭐ Star the Project!

If this repository helped you demystify the inner workings of Large Language Models, please **give us a star**! It helps others find this educational curriculum and encourages us to add more lessons.

---
*Built with ❤️ to foster open, transparent, and code-level understanding of Artificial Intelligence.*
