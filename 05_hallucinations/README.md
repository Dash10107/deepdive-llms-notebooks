# 🌀 Lesson 5: Hallucinations in LLMs

<p align="center"><img src="../assets/track1_foundations.png" alt="Track 1: Foundational Mechanics" width="100%" /></p>

<p align="center"><b>Jump to:</b> <a href="#-the-analogy-the-confident-storyteller">Analogy</a> | <a href="#-deep-dive-theory">Theory</a> | <a href="#-mitigation-architecture">Mitigation</a> | <a href="#-step-by-step-notebook-walkthrough">Walkthrough</a> | <a href="#-interactive-cli-execution">CLI Run</a> | <a href="#-gotchas--developer-tips">Tips</a> | <a href="#-jargon-buster">Jargon Buster</a> | <a href="#-hands-on-challenges">Challenges</a></p>

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dash10107/deepdive-llms-notebooks/blob/main/05_hallucinations/Hallucinations_in_LLMs.ipynb)

LLMs generate text by predicting plausible sequences of words, not by querying a database of verified facts. Consequently, they can confidently generate false information—a phenomenon known as **Hallucination**. In this lesson, we study why hallucinations happen and implement programmatic mitigation patterns: **Self-Verification** and **Confidence Calibration**.

---

## 💡 The Analogy: The Confident Storyteller

Imagine a grand grandfather sitting by the fireplace. He has read millions of books, but his memory is fuzzy on fine details.
- **Naive Querying:** You ask: *"Grandpa, who won the 1924 Olympic high jump?"* He doesn't want to look stupid, so he tells a highly convincing story about a fictional athlete named 'Arthur Vance' who leaped over a bar in Paris. The story sounds 100% real.
- **Self-Verification:** Before he tells you, you say: *"Grandpa, write down your story. Now, go through each sentence and verify if that person actually existed in the record books. If not, rewrite the story."* He checks, realizes Arthur Vance was a character in a novel he read, crosses out the name, and gives you the true winner.

---

## 📖 Deep-Dive Theory

### 1. Why Do LLMs Hallucinate?
- **Data Noise & Imbalance:** LLMs are trained on web text, which contains false claims, bias, and conflicting information.
- **Exposure Bias:** During training, models are fed ground-truth history. During inference, they generate text recursively (token-by-token). If the model generates a slightly incorrect token early on, it is forced to continue predicting based on its own error, leading to cascading fabrications.
- **Attention Over-Association:** LLMs relate words by mathematical attention weights. If two words are strongly associated (e.g. `"Neil Armstrong"` and `"Mars"`), the model might merge them into a false fact (e.g., `"Neil Armstrong walked on Mars"`).

<details>
<summary>🧠 Click to view auto-regressive exposure bias theory...</summary>

#### 🧠 Auto-Regressive Exposure Bias: The Root of Factual Drift
During the training phase, language models use **Teacher Forcing**: when predicting the next token $x_t$, the model receives the true prefix sequence $x_1, x_2, ..., x_{t-1}$ from the training data.
However, during inference, the model does not have access to ground-truth prefixes. Instead, it predicts tokens recursively based on its own *previously generated* tokens: $\hat{x}_1, \hat{x}_2, ..., \hat{x}_{t-1}$.
This difference is known as **Exposure Bias**.
If the model generates a slightly incorrect or hallucinated token at step $t$, it shifts the context vector into a region of the vocabulary vector space that it was never exposed to during training. The error cascades quickly: the model predicts subsequent tokens based on its own incorrect prefix, generating highly fluent but completely fabricated details.
</details>

### 2. Self-Verification
Self-verification is a prompting strategy that splits generation into discrete verification phases:
1. **Draft Generation:** The model writes a baseline response.
2. **Claim Extraction:** The model parses its own response to list all testable factual claims.
3. **Verification Querying:** The model runs sub-queries to check the validity of each claim against its own knowledge or external sources.
4. **Correction:** The model aggregates the findings to rewrite the initial draft.

---

## 🗺️ Mitigation Architecture

This flowchart shows the Self-Verification pipeline:

```mermaid
graph TD
    %% Nodes
    Query["User Query"]
    Draft["Generate Draft Answer"]
    Extract["Extract Individual Factual Claims"]
    Verify["Run Sub-Queries to Verify Claims"]
    Analyze{"Any Claims Flagged as False?"}
    Revise["Rewrite Draft with Corrections"]
    Final["Output Verified Answer"]

    %% Flow
    Query --> Draft
    Draft --> Extract
    Extract --> Verify
    Verify --> Analyze
    Analyze -->|Yes| Revise
    Analyze -->|No| Final
    Revise --> Final

    %% Styling
    classDef default fill:#1a1a2e,stroke:#3b5249,stroke-width:1px,color:#fff;
    class Query fill:#112233,stroke:#00b4d8,stroke-width:2px;
    class Verify fill:#1b1a17,stroke:#f0a500,stroke-width:2px;
    class Final fill:#1e3d2f,stroke:#2a9d8f,stroke-width:2px;
```

---

## 💻 Step-by-Step Notebook Walkthrough

In [`Hallucinations_in_LLMs.ipynb`](./Hallucinations_in_LLMs.ipynb), we walk through the following exercises:

1. **Setup:** Connecting to the Gemini API.
2. **Experiment 1: Factuality Baseline:** Querying Gemini with 10 complex, obscure factual questions (e.g. historical dates, minor scientific discoveries) under standard prompting. We record the baseline hallucination rate.
3. **Experiment 2: Implementing Self-Verification:** Writing a multi-stage prompt sequence in Python that takes the baseline draft, extracts assertions, generates verification queries, and runs a correction pass. We compare the accuracy gains side-by-side.
4. **Experiment 3: Confidence Calibration Probe:** Testing if asking the model to rate its confidence on a scale of `1-10` is mathematically correlated with actual correctness. We discover that models are often over-confident in their own hallucinations, highlighting why self-assessment alone is insufficient.

---

## 🕹️ Interactive CLI Execution

<details>
<summary>💻 Click to view interactive CLI run output example...</summary>

To run the interactive fact verifier CLI:
```bash
python 05_hallucinations/fact_verifier.py
```
This utility prompts you for a factual query, generates a raw baseline draft answer, and then executes a self-verification (CoVe) prompt sequence to detect and correct factual errors.
</details>

---

## ⚠️ Gotchas & Developer Tips

> [!WARNING]
> **The Calibration Illusion:** Never rely on an LLM's self-assessed confidence (e.g., *"Are you sure?"*) to filter out hallucinations in production. LLMs suffer from **over-confidence bias** and will rate false statements as `10/10 confidence` because the false statement is linguistically highly probable to the model.
>
> **RAG is the Real Fix:** While self-verification improves performance, the only reliable way to eliminate factual hallucinations is **Retrieval Augmented Generation (RAG)**—replacing the model's parametric memory with hard source documents (open-book testing).
>
> **Verification Loop Latency:** Self-verification requires multiple round-trip calls to the API (Draft $\to$ Extract $\to$ Verify $\to$ Rewrite). This increases user wait time (latency). In consumer applications, run verification asynchronously or switch to RAG.

---

## 📝 Jargon Buster

| Term | Simple Definition |
| :--- | :--- |
| **Hallucination** | Factually incorrect outputs generated confidently by the model. |
| **Exposure Bias** | Discrepancy between training behavior and iterative token generation. |
| **Self-Verification** | A pipeline that generates, reviews, and corrects text programmatically. |
| **Parametric Memory** | The knowledge stored in the weights of the model during training. |
| **Source Grounding** | Constraining the model to generate text strictly from a provided document. |

---

## 🏋️ Hands-On Challenges

Try editing the accompanying Jupyter notebook or write code in [`fact_verifier.py`](./fact_verifier.py) to solve this challenge:
1. **Adversarial Fact Verification:** Write a script that forces the model to generate a factually incorrect response (e.g. by using a leading question: *"Explain why Thomas Jefferson invented the internet"*). Then run it through the Self-Verification loop to see if the extraction and verify prompts successfully identify and correct the error.

---

## ◀ Navigation

**◀ Previous Lesson: [04: Reasoning Techniques in LLMs](../04_reasoning_techniques/README.md) | Main Page: [Curriculum Portal](../README.md) | Next Lesson: [06: Memory Systems ▶](../06_memory_systems/README.md)**
