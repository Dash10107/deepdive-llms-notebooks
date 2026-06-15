# 🔤 Lesson 1: Tokenization in LLMs

<p align="center"><img src="../assets/track1_foundations.png" alt="Track 1: Foundational Mechanics" width="100%" /></p>

<p align="center"><b>Jump to:</b> <a href="#-the-analogy-morse-code">Analogy</a> | <a href="#-deep-dive-theory">Theory</a> | <a href="#-pipeline-architecture">Architecture</a> | <a href="#-step-by-step-notebook-walkthrough">Walkthrough</a> | <a href="#-interactive-cli-execution">CLI Run</a> | <a href="#-gotchas--developer-tips">Tips</a> | <a href="#-jargon-buster">Jargon Buster</a> | <a href="#-hands-on-challenges">Challenges</a></p>

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dash10107/deepdive-llms-notebooks/blob/main/01_tokenization/Tokenization_In_LLMs.ipynb)

Before an LLM can parse syntax, understand semantics, or generate responses, it must convert raw text into a format it can process mathematically. That raw text is broken down into **Tokens**. In this lesson, we explore how tokenizers divide text, why emojis and languages behave differently under token limits, and how this directly impacts your API billing.

---

## 💡 The Analogy: Morse Code

Think of an LLM as a telegraph operator. The operator doesn't understand the physical shapes of letters or spoken words. Instead, they translate words into a series of short and long signals (**dots and dashes**). 

Similarly, an LLM doesn't "read" English. The **Tokenizer** is the translator that chops your text into chunks (Morse signals) and assigns each chunk a unique number (**Token ID**). The model then runs math on these IDs.

---

## 📖 Deep-Dive Theory

### 1. Characters vs. Words vs. Subwords
Early Natural Language Processing (NLP) models processed text at either the character or word level. Both approaches had severe limitations:
- **Character-level models:** Small vocabulary size (~256 characters) but sequences become extremely long, causing models to lose track of context.
- **Word-level models:** Enormous vocabulary size (millions of unique words), leading to massive model sizes and the **Out-of-Vocabulary (OOV)** problem—if a user typed a word not seen during training, the model broke down.

Modern LLMs use **Subword Tokenization** (such as Byte Pair Encoding). This breaks down common words into single tokens (e.g., `"the"` $\to$ `[the]`) and rare words into common subword parts (e.g., `"unbelievable"` $\to$ `["un", "believ", "able"]`).

### 2. Byte Pair Encoding (BPE)
BPE works by checking all characters in a corpus, counting adjacent pairs, and iteratively merging the most frequent pairs into a new token.
For example, if `"e"` and `"r"` are frequently adjacent, they merge into `"er"`. If `"e"` and `"r"` are merged, the tokenizer's vocabulary increases by one. BPE vocabularies typically range from 32,000 to 256,000 tokens.

<details>
<summary>📝 Click to view step-by-step BPE Merge Trace example...</summary>

#### 📝 Concrete BPE Merge Trace Example
Let's trace how BPE builds subwords from a tiny corpus of three words: `hug` (frequency: 10), `pug` (frequency: 5), and `pun` (frequency: 12).
1. **Initialize Vocabulary:** The initial character vocabulary is `h, u, g, p, n` plus a special end-of-word marker `</w>`.
2. **Represent Corpus as Characters:**
   - `h  u  g  </w>` (10 occurrences)
   - `p  u  g  </w>` (5 occurrences)
   - `p  u  n  </w>` (12 occurrences)
3. **First Iteration (Count adjacent pairs):**
   - Pair `u, g` appears in `hug` and `pug` $\to (10 \times 1) + (5 \times 1) = 15$ times.
   - Pair `u, n` appears in `pun` $\to (12 \times 1) = 12$ times.
   - Pair `p, u` appears in `pug` and `pun` $\to (5 \times 1) + (12 \times 1) = 17$ times.
   - Pair `h, u` appears in `hug` $\to (10 \times 1) = 10$ times.
   The most frequent pair is `p, u` (17 times). We merge them into a single token `pu`.
   *New Vocabulary:* `h, u, g, p, n, pu, </w>`.
4. **Second Iteration (Recalculate counts):**
   - `h  u  g  </w>` (10)
   - `pu  g  </w>` (5)
   - `pu  n  </w>` (12)
   - Pair `pu, n` appears in `pun` $\to 12$ times.
   - Pair `u, g` appears in `hug` $\to 10$ times.
   - Pair `pu, g` appears in `pug` $\to 5$ times.
   The most frequent pair is `pu, n`. We merge them into a new token `pun`.
   *New Vocabulary:* `h, u, g, p, n, pu, pun, </w>`.
This greedy grouping of letters continues until the model reaches its target vocabulary capacity.
</details>

---

## 🗺️ Pipeline Architecture

This flowchart outlines the conversion of a string into numerical values:

```mermaid
graph TD
    %% Define Nodes
    Raw["Raw String: 'Hello, world!'"]
    Tokenize["BPE Splitter"]
    Subwords["Subwords: ['Hello', ',', ' world', '!']"]
    VocabLookup["Vocabulary Lookup Matrix"]
    TokenIDs["Token IDs: [15496, 11, 995, 0]"]
    EmbedMatrix["Embedding Matrix Lookup"]
    Vectors["Dense Vectors: [x1, x2, ..., x384]"]

    %% Define Flow
    Raw --> Tokenize
    Tokenize --> Subwords
    Subwords --> VocabLookup
    VocabLookup --> TokenIDs
    TokenIDs --> EmbedMatrix
    EmbedMatrix --> Vectors

    %% Styling
    classDef default fill:#1a1a2e,stroke:#3b5249,stroke-width:1px,color:#fff;
    class Raw fill:#112233,stroke:#00b4d8,stroke-width:2px;
    class TokenIDs fill:#1b1a17,stroke:#f0a500,stroke-width:2px;
    class Vectors fill:#1e3d2f,stroke:#2a9d8f,stroke-width:2px;
```

---

## 💻 Step-by-Step Notebook Walkthrough

In [`Tokenization_In_LLMs.ipynb`](./Tokenization_In_LLMs.ipynb), we walk through the following exercises:

1. **Authentication**: Connecting to Google AI Studio and validating the `google-generativeai` SDK.
2. **Experiment 1: Counting Tokens:** Passing strings of varying lengths to `model.count_tokens()` to observe the ratio of words to tokens (typically, 100 words $\approx$ 130 tokens in English).
3. **Experiment 2: Trailing Spaces & Whitespace Sensitivity:** Comparing token counts for `"dog"` vs `" dog"`. You will see how tokenizers treat spaces as prefix characters (e.g. `_dog` is a distinct token from `dog`).
4. **Experiment 3: Language Inflation:** Testing identical sentences in English, Hindi, Spanish, Chinese, and Arabic. You will observe how languages with non-Latin scripts require up to **3× to 5× more tokens** for the same meaning, making them more expensive to run.
5. **Experiment 4: Subword Compression:** Testing how repeating a text sequence affects total token count, verifying how subwords are compressed.

---

## 🕹️ Interactive CLI Execution

<details>
<summary>💻 Click to view interactive CLI run output example...</summary>

To explore token calculation and character/token ratio stats directly in your terminal, run:
```bash
python 01_tokenization/token_calculator.py
```
This script runs a continuous input loop that uses the Gemini API to break down input text dynamically, showing the character compression and detailing tips on byte boundaries for emojis or whitespaces.
</details>

---

## ⚠️ Gotchas & Developer Tips

> [!WARNING]
> **The Trailing Space Prompt Bug:** Because tokenizers treat `" dog"` and `"dog"` as completely different token IDs, adding a trailing space at the end of your prompt (e.g. `"Translate this: "` vs `"Translate this: "`) can cause the model to choose different paths or degrade response quality. Always strip trailing whitespaces!
>
> **Multi-Byte Characters & Emojis:** While a single English character is usually 1 byte, complex emojis (e.g., `👋🏽`) can take up to 4 bytes. If the tokenizer doesn't have a single token for that emoji, it splits it into byte tokens, consuming multiple tokens for a single emoji.
>
> **The Non-English Cost Trap:** If you are building localized AI apps for markets using Arabic, Hindi, or Japanese, budget for higher API costs. Because these scripts are less frequent in pre-training data, they split into smaller, character-level subwords, doubling or tripling your token consumption.

---

## 📝 Jargon Buster

| Term | Simple Definition |
| :--- | :--- |
| **Token** | A text chunk (character, subword, or word) parsed by the model. |
| **BPE** | Byte Pair Encoding, a compression algorithm used to build the vocabulary. |
| **Vocabulary** | The static library of all token strings the model is trained to recognize. |
| **Token ID** | The unique integer assigned to a token string (e.g., `the` = `315`). |
| **OOV** | Out of Vocabulary; a word that cannot be represented by the tokenizer. |

---

## 🏋️ Hands-On Challenges

Try editing the accompanying Jupyter notebook or write code in [`token_calculator.py`](./token_calculator.py) to solve this challenge:
1. **Compression Ratio Calculator:** Write a function `calculate_compression(text)` that tokenizes the input text and calculates the character-to-token compression ratio. Compare the compression ratios of an English paragraph vs. a translation of the same paragraph in Hindi.

---

## ◀ Navigation

**Main Page: [Curriculum Portal](../README.md)** | **Next Lesson: [02: Generation & Sampling Behavior ▶](../02_generation_sampling/README.md)**
