# 🧩 Lesson 4: Reasoning Techniques in LLMs

<p align="center"><img src="../assets/track1_foundations.png" alt="Track 1: Foundational Mechanics" width="100%" /></p>

<p align="center"><b>Jump to:</b> <a href="#-the-analogy-solving-a-math-riddle">Analogy</a> | <a href="#-deep-dive-theory">Theory</a> | <a href="#-search-trees-in-action">Search Trees</a> | <a href="#-step-by-step-notebook-walkthrough">Walkthrough</a> | <a href="#-interactive-cli-execution">CLI Run</a> | <a href="#-gotchas--developer-tips">Tips</a> | <a href="#-jargon-buster">Jargon Buster</a> | <a href="#-hands-on-challenges">Challenges</a></p>

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dash10107/deepdive-llms-notebooks/blob/main/04_reasoning_techniques/Reasoning_Techniques_In_LLMs.ipynb)

Standard prompting asks an LLM for an answer directly, forcing it to generate the final token before doing the computational work. Reasoning techniques modify this behavior, giving the model "thinking space" to compute intermediate steps. In this lesson, we study **Chain of Thought (CoT)**, **Self-Consistency**, and **Tree of Thoughts (ToT)**.

---

## 💡 The Analogy: Solving a Math Riddle

Imagine someone asks you to solve a complex math riddle: *"A farmer has 17 sheep, all but 9 die. How many are left?"*
- **Standard Prompting:** You are forced to shout the final answer within $0.5$ seconds. You might blurt out `"8"` (doing 17 - 9) because your brain pattern-matched the numbers too quickly. You fail.
- **Chain of Thought:** You are allowed to think out loud: *"Okay, the riddle says 'all but 9 die'. That means 9 sheep are still alive, and the rest died. So, the number of living sheep left is 9."* By talking step-by-step, you solve it correctly.
- **Self-Consistency:** You ask 5 people in the room to think out loud individually. Four of them say `"9"`, and one says `"8"`. You take a majority vote and choose `"9"`.
- **Tree of Thoughts:** You draw a diagram of options. You check path A: *"What if 'all but 9 die' means 17 - 9?"* You write down the consequence. You evaluate it: *"Wait, that doesn't make linguistic sense."* You backtrack, cross out path A, and explore path B: *"What if 'all but 9' is a literal statement?"* You follow it to success.

---

## 📖 Deep-Dive Theory

### 1. Chain of Thought (CoT)
LLMs use a feed-forward architecture. The computational work spent generating a token is constant. If you ask a complex question that requires 10 steps of logic, the model cannot solve it in a single token. By prompting the model to explain its steps first (`"Let's think step by step"`), you force it to write down the reasoning chain. Each token generated becomes part of its context window, serving as working memory for the next calculations.

### 2. Self-Consistency
Self-consistency takes advantage of the fact that a complex problem often has multiple reasoning paths that lead to the same correct answer. By setting a high temperature (e.g., `0.7`), we sample multiple paths from the model. Correct paths are likely to converge on the same final answer, while incorrect paths will diverge into random wrong answers.

<details>
<summary>⚖️ Click to view self-consistency voting mathematical formulation...</summary>

#### ⚖️ Self-Consistency Voting: Mathematical Formulation
Self-consistency samples multiple distinct reasoning paths from a model to find the most stable answer.
Let $Q$ be the input query, and $A = \{a_1, a_2, ..., a_m\}$ be the set of possible final answers. We draw $N$ independent reasoning paths $R_1, R_2, ..., R_N$ from the model using a sampling temperature $T > 0$.
Each reasoning path $R_i$ leads to a candidate answer $A_i$. The self-consistency decision rule selects the final answer by taking a majority vote:

$$A^* = \arg\max_{a} \sum_{i=1}^{N} \mathbb{I}(A_i = a)$$

Where $\mathbb{I}$ is the indicator function (returns $1$ if $A_i = a$, else $0$). Random reasoning errors tend to diverge into unique incorrect answers, whereas logical paths converge. Voting aggregates this consensus mathematically.
</details>

### 3. Tree of Thoughts (ToT)
For complex tasks (like writing a novel outline, solving Sudoku, or writing a compiler), linear reasoning is not enough. ToT frames reasoning as a search tree over text nodes (thoughts). A controller script queries the LLM to:
1. **Generate candidate thoughts** for the next step.
2. **Evaluate** each candidate state (e.g., classifying them as `Keep`, `Discard`, or `Success`).
3. Use algorithms like **Breadth-First Search (BFS)** or **Depth-First Search (DFS)** to traverse the states, backtracking when it hits a dead end.

---

## 🗺️ Search Trees in Action

This diagram shows how Tree of Thoughts backtracks compared to linear Chain of Thought:

```mermaid
graph TD
    %% CoT
    subgraph "Chain of Thought (Linear)"
        A[Input Query] --> B[Thought 1] --> C[Thought 2] --> D[Final Answer]
    end

    %% ToT
    subgraph "Tree of Thoughts (Search)"
        E[Input Query] --> F[Generate Step 1 Candidates]
        F --> G[Thought 1.1]
        F --> H[Thought 1.2]
        
        G --> I[Evaluate: Candidate is Good]
        H --> J[Evaluate: Candidate is Dead-End]
        
        I --> K[Generate Step 2 Candidates]
        K --> L[Thought 2.1]
        
        J -->|Discard and Backtrack| F
    end

    %% Styling
    classDef default fill:#1a1a2e,stroke:#3b5249,stroke-width:1px,color:#fff;
    class D fill:#1e3d2f,stroke:#2a9d8f,stroke-width:2px;
    class J fill:#4a1c1c,stroke:#e63946,stroke-width:2px;
```

---

## 💻 Step-by-Step Notebook Walkthrough

In [`Reasoning_Techniques_In_LLMs.ipynb`](./Reasoning_Techniques_In_LLMs.ipynb), we walk through the following exercises:

1. **Setup:** Configuring the Gemini Flash API.
2. **Experiment 1: Zero-Shot Chain of Thought:** We feed math word puzzles (e.g. *"A box contains 5 red balls, 3 green balls..."*) to baseline prompting vs. CoT prompting. We compare output steps and correctness.
3. **Experiment 2: Self-Consistency Runner:** Writing a Python wrapper that submits the same logic puzzle 5 times in parallel at $T=0.7$, parses the outputs, and runs a majority vote algorithm.
4. **Experiment 3: Tree of Thoughts Simulation:** Setting up a simple evaluator loop where the model proposes 3 possible mathematical next-steps, evaluates them, discards the incorrect ones, and proceeds only along the successful branch.

---

## 🕹️ Interactive CLI Execution

<details>
<summary>💻 Click to view interactive CLI run output example...</summary>

To run the logical puzzle reasoning solver directly from your terminal:
```bash
python 04_reasoning_techniques/reasoning_solver.py
```
This script prompts you for a logical puzzle or mathematical word problem, runs standard direct prompting vs Chain of Thought, and displays the differences in logic generation step-by-step.
</details>

---

## ⚠️ Gotchas & Developer Tips

> [!WARNING]
> **The Cost Multiplication of Self-Consistency:** Running 5 or 10 iterations of a prompt to get a majority vote multiplies your API cost by **5× or 10×**. Use self-consistency only for high-value offline tasks (like generating code or compiling data) where accuracy is critical and latency is not a bottleneck.
>
> **CoT is Not Always Necessary:** For simple classification, translation, or structural mapping tasks, adding `"Let's think step by step"` increases latency and token count unnecessarily without improving accuracy. Only use CoT when the task requires multi-step logic.
>
> **Backtracking Overhead:** Implementing a full Tree of Thoughts requires managing state histories in python, which can lead to complex prompt construction and recursive API calls. Use lightweight search libraries or agent frameworks to manage ToT in production.

---

## 📝 Jargon Buster

| Term | Simple Definition |
| :--- | :--- |
| **Chain of Thought** | Forcing the model to output intermediate logical steps before the final answer. |
| **Self-Consistency** | Sampling multiple reasoning paths and taking the majority vote on the answer. |
| **Tree of Thoughts** | A search-based reasoning framework allowing backtracking and tree traversal. |
| **BFS / DFS** | Search algorithms (Breadth-First and Depth-First) used to navigate ToT states. |
| **Backtracking** | Returning to a previous node in the decision tree when a path fails. |

---

## 🏋️ Hands-On Challenges

Try editing the accompanying Jupyter notebook or write code in [`reasoning_solver.py`](./reasoning_solver.py) to solve this challenge:
1. **ToT DFS Solver:** Implement a Depth-First Search controller loop in python that recursively queries the model to solve a simple "Game of 24" math cards puzzle, backtracking when the evaluated state score is classified as `Discard`.

---

## ◀ Navigation

**◀ Previous Lesson: [03: Prompting Patterns](../03_prompting_patterns/README.md) | Main Page: [Curriculum Portal](../README.md) | Next Lesson: [05: Hallucinations in LLMs ▶](../05_hallucinations/README.md)**
