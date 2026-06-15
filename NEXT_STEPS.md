# 🚀 Advanced Learning: Next Steps

Congratulations on completing the core **Understanding LLMs (Deep Dive)** curriculum! You now possess a solid code-level understanding of tokenization, probability distributions, prompting patterns, reasoning search spaces, custom memory buffers, embeddings vector calculations, ReAct agents, and quantitative evaluations.

Once you are ready to take your LLM engineering skills to the next level, here is the advanced roadmap we recommend following.

---

## 🗺️ Advanced Learning Roadmap

```mermaid
graph TD
    A["Core Course Completed"] --> B["Track 1: Fine-Tuning & Alignment"]
    A --> C["Track 2: Local Deployment & Serving"]
    A --> D["Track 3: Production RAG & Agents"]

    subgraph "Track 1"
        B --> B1["Parameter-Efficient Fine-Tuning: PEFT / LoRA"]
        B1 --> B2["Preference Alignment: DPO / RLHF"]
    end

    subgraph "Track 2"
        C --> C1["Model Compression: GGUF / AWQ / GPTQ"]
        C1 --> C2["High-Throughput Engines: vLLM / Ollama"]
    end

    subgraph "Track 3"
        D --> D1["Advanced RAG: Rerankers & GraphRAG"]
        D1 --> D2["Stateful Multi-Agent Frameworks: LangGraph"]
    end

    style A fill:#1e3d2f,stroke:#2a9d8f,stroke-width:2px,color:#fff
    style B2 fill:#1b1a17,stroke:#f0a500,stroke-width:1.5px,color:#fff
    style C2 fill:#1b1a17,stroke:#f0a500,stroke-width:1.5px,color:#fff
    style D2 fill:#1b1a17,stroke:#f0a500,stroke-width:1.5px,color:#fff
```

---

## 📖 Deep Dive into Advanced Tracks

### Track 1: Fine-Tuning & Preference Alignment
While prompting conditions model outputs (In-Context Learning), **Fine-Tuning** actually updates the weights of the neural network to teach the model new skills, formats, or domain-specific styles.
- **Supervised Fine-Tuning (SFT):** Training a model on question-answer instruction datasets using standard cross-entropy loss.
- **PEFT & LoRA (Low-Rank Adaptation):** Instead of updating all billions of parameters, LoRA freezes the original model layers and injects small, trainable matrices, reducing memory costs by **95%**.
- **Direct Preference Optimization (DPO):** Directly aligns model weights with human feedback (preferred answers vs. rejected answers) without running expensive reward model loops (RLHF).

---

### Track 2: Local serving & Quantization
Running models on private hardware requires scaling down memory footprints to fit consumer GPUs (like an RTX 4090 or Apple Silicon).
- **Quantization:** Converting weights from high-precision floats (FP32/FP16) to low-precision integers (INT4, INT8) with minimal accuracy loss.
  - **GGUF:** Format optimized for CPU-based serving (using llama.cpp).
  - **AWQ / GPTQ:** Formats optimized for GPU-accelerated environments.
- **Serving Engines:** Deploying models behind fast APIs using:
  - **vLLM:** Uses PagedAttention to boost serving throughput by up to **24×**.
  - **Ollama:** A lightweight framework to run and manage models locally.

---

### Track 3: Production RAG & Multi-Agent Orchestration
Standard RAG (Lesson 8) and simple ReAct agents (Lesson 9) fail when scaling to enterprise documents or complex business logics.
- **Advanced RAG Patterns:**
  - **Rerankers (Cross-Encoders):** Re-ordering retrieved documents using a secondary classification model to guarantee the most relevant facts sit at the very top of the prompt.
  - **GraphRAG:** Extracting structured Knowledge Graphs from source documents to enable reasoning across highly interconnected information databases.
- **Multi-Agent Systems:** Structuring applications as teams of collaborative agents (e.g. using **LangGraph** or **CrewAI**) where separate models manage independent state loops, communicate using structured schemas, and perform complex planning.

---

## 🛠️ Recommended Tools & Repositories to Explore

| Technology | Purpose | Recommended GitHub Project |
| :--- | :--- | :--- |
| **Fine-Tuning** | Easy-to-use LLM trainer | [Unsloth](https://github.com/unslothai/unsloth) |
| **Local Serving** | High-performance inference engine | [vLLM](https://github.com/vllm-project/vllm) |
| **Local Serving** | Single-command local models | [Ollama](https://github.com/ollama/ollama) |
| **Advanced RAG** | Document processing pipelines | [LlamaIndex](https://github.com/run-llama/llama_index) |
| **Multi-Agent** | Stateful graph orchestration | [LangGraph](https://github.com/langchain-ai/langgraph) |

---
**◀ Back to [Curriculum Portal](./README.md)**
