# 📊 Lesson 2: Generation & Sampling Behavior

<p align="center"><img src="../assets/track1_foundations.png" alt="Track 1: Foundational Mechanics" width="100%" /></p>

<p align="center"><b>Jump to:</b> <a href="#-the-analogy-choosing-paint-colors">Analogy</a> | <a href="#-deep-dive-theory">Theory</a> | <a href="#-pipeline-architecture">Architecture</a> | <a href="#-step-by-step-notebook-walkthrough">Walkthrough</a> | <a href="#-interactive-cli-execution">CLI Run</a> | <a href="#-gotchas--developer-tips">Tips</a> | <a href="#-jargon-buster">Jargon Buster</a> | <a href="#-hands-on-challenges">Challenges</a></p>

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dash10107/deepdive-llms-notebooks/blob/main/02_generation_sampling/Generation_&_Sampling_Behaviour.ipynb)

LLMs do not lookup answers in a database; they predict the next word, one token at a time. The choices they make are governed by a probability distribution over their entire vocabulary. In this lesson, we dive into the parameters that shape this distribution—specifically **Temperature**, **Top-K**, and **Top-P**—and how they control creativity, coherence, and predictability.

---

## 💡 The Analogy: Choosing Paint Colors

Imagine you are hiring a designer to paint your room.
- **Low Temperature (The Conservative Designer):** They only look at the top 2 most popular paint colors. They always play it safe, choosing beige or white. The result is clean and predictable, but boring.
- **High Temperature (The Avant-Garde Designer):** They look at all 500 paint samples in their folder. They might choose bright pink, neon green, or electric blue. The result is highly creative, but might look terrible.
- **Top-K / Top-P (The Quality Inspector):** Before the designer picks a color, the inspector removes all samples that are ugly or make no sense, restricting choices only to the most reasonable options.

---

## 📖 Deep-Dive Theory

### 1. Logits and the Softmax Function
At the final layer of an LLM, the model outputs raw numerical scores called **logits** ($z_i$) for every single token in its vocabulary. To turn these raw numbers into percentages (probabilities), the model runs them through the **Softmax** function:

$$P(t_i) = \frac{e^{z_i}}{\sum_j e^{z_j}}$$

### 2. Temperature scaling ($T$)
Temperature is a divisor applied to logits *before* the Softmax is calculated. It changes the probability curve:

$$P(t_i) = \frac{e^{z_i / T}}{\sum_j e^{z_j / T}}$$

- **When $T = 1.0$:** The probabilities are unchanged (default scaling).
- **When $T \to 0$:** The gap between the highest logit and other logits approaches infinity. The most likely token gets a probability of $100\%$, making the model completely deterministic (always outputs the exact same text).
- **When $T > 1.0$ (e.g. $T = 1.5$):** Logits are divided by a larger number, flattening the differences. The top choice's probability drops, and lower-ranked tokens become viable options, leading to highly creative outputs.

<details>
<summary>🧮 Click to view logit scaling math example...</summary>

#### 🧮 Logit Scaling Mathematical Example
Let's trace how temperature changes the probability distribution for three next-token candidates: `"apple"` (logit $z_1 = 4.0$), `"banana"` (logit $z_2 = 2.0$), and `"carrot"` (logit $z_3 = 1.0$).

1. **Scenario A: Standard Temperature ($T = 1.0$)**
   - scaled logits = $[4.0 / 1.0, 2.0 / 1.0, 1.0 / 1.0] = [4.0, 2.0, 1.0]$
   - Calculate exponentials: $e^{4.0} \approx 54.60$, $e^{2.0} \approx 7.39$, $e^{1.0} \approx 2.72$. (Sum = $64.71$)
   - **Probabilities:**
     - $P(\text{"apple"}) = 54.60 / 64.71 \approx \mathbf{84.4\%}$
     - $P(\text{"banana"}) = 7.39 / 64.71 \approx \mathbf{11.4\%}$
     - $P(\text{"carrot"}) = 2.72 / 64.71 \approx \mathbf{4.2\%}$

2. **Scenario B: High Temperature ($T = 2.0$)**
   - scaled logits = $[4.0 / 2.0, 2.0 / 2.0, 1.0 / 2.0] = [2.0, 1.0, 0.5]$
   - Calculate exponentials: $e^{2.0} \approx 7.39$, $e^{1.0} \approx 2.72$, $e^{0.5} \approx 1.65$. (Sum = $11.76$)
   - **Probabilities:**
     - $P(\text{"apple"}) = 7.39 / 11.76 \approx \mathbf{62.8\%}$
     - $P(\text{"banana"}) = 2.72 / 11.76 \approx \mathbf{23.1\%}$
     - $P(\text{"carrot"}) = 1.65 / 11.76 \approx \mathbf{14.1\%}$
   *Insight:* The probability curve flattened. The top candidate dropped by $21.6\%$, whereas the options `"banana"` and `"carrot"` gained substantial likelihood.

3. **Scenario C: Low Temperature ($T = 0.1$)**
   - scaled logits = $[4.0 / 0.1, 2.0 / 0.1, 1.0 / 0.1] = [40.0, 20.0, 10.0]$
   - Calculate exponentials: $e^{40.0} \approx 2.35 \times 10^{17}$, $e^{20.0} \approx 4.85 \times 10^{8}$, $e^{10.0} \approx 2.20 \times 10^{4}$.
   *Insight:* The exponential for logit 40 completely dominates the sum. The probability of choosing `"apple"` is mathematically $99.99999...\%$, making choice generation deterministic.
</details>

### 3. Top-K and Top-P (Nucleus Sampling)
To prevent the model from choosing completely nonsensical tokens at high temperatures, we apply filters:
- **Top-K:** The model filters out all tokens except the top $K$ most likely candidates.
- **Top-P (Nucleus):** The model dynamically sizes the pool of candidates. It sorts tokens by probability and keeps only the top group whose cumulative probability sums to $P$ (e.g., $P = 0.90$). If the model is highly confident, the pool is small (1–2 tokens). If the model is confused, the pool expands.

---

## 🗺️ Pipeline Architecture

This diagram shows how logits are processed recursively to generate a sentence:

```mermaid
graph TD
    %% Nodes
    Prompt["Current Prompt Context"]
    ForwardPass["LLM Forward Pass"]
    Logits["Raw Logits Vector"]
    Scale["Scale Logits by Temperature: Logits / T"]
    Filters["Apply Top-K / Top-P Filters"]
    Softmax["Softmax Layer: Convert to Percentages"]
    Sampler["Select Token from Distribution"]
    Append["Append Selected Token to Prompt"]
    EOS{"Is Token [EOS]?"}
    Output["Output Text"]

    %% Flow
    Prompt --> ForwardPass
    ForwardPass --> Logits
    Logits --> Scale
    Scale --> Filters
    Filters --> Softmax
    Softmax --> Sampler
    Sampler --> Append
    Append --> EOS
    EOS -->|No| Prompt
    EOS -->|Yes| Output

    %% Styling
    classDef default fill:#1a1a2e,stroke:#3b5249,stroke-width:1px,color:#fff;
    class Prompt fill:#112233,stroke:#00b4d8,stroke-width:2px;
    class Sampler fill:#1b1a17,stroke:#f0a500,stroke-width:2px;
    class Output fill:#1e3d2f,stroke:#2a9d8f,stroke-width:2px;
```

---

## 💻 Step-by-Step Notebook Walkthrough

In [`Generation_&_Sampling_Behaviour.ipynb`](./Generation_%26_Sampling_Behaviour.ipynb), we walk through the following exercises:

1. **Authentication & Setup:** Configuring the Gemini Flash API connection.
2. **Experiment 1: The Deterministic Test:** Running the same creative prompt 5 times at `temperature=0.0`. You will verify that the outputs are identical down to the last character.
3. **Experiment 2: High-Temperature Creativity:** Running the prompt at `temperature=1.5`. You will observe how the model changes its narrative path and vocabulary selection.
4. **Experiment 3: Log Probabilities Inspection:** Capturing the logits from the API to display the top 5 next-token options for a sentence, letting you see the model's internal decision matrix.
5. **Experiment 4: Input vs. Output Tokens:** Measuring how token sizes grow over a conversation, noting the pricing difference between input tokens (cheaper) and output tokens (more expensive).

---

## 🕹️ Interactive CLI Execution

<details>
<summary>💻 Click to view interactive CLI run output example...</summary>

To run the interactive sampling explorer and experiment with parameter settings directly:
```bash
python 02_generation_sampling/sampling_explorer.py
```
This utility prompts you for a creative prompt, lets you adjust temperature and Top-P values, and prints out the generated text alongside detailed explanations of the active parameters.
</details>

---

## ⚠️ Gotchas & Developer Tips

> [!WARNING]
> **GPU Non-Determinism at Temp 0:** Many developers believe setting `temperature=0` guarantees identical responses. However, because of parallel floating-point operations on NVIDIA/Google hardware, the order of additions can change slightly. For long outputs, this minor rounding error can shift logits enough to select a different token, causing the model to diverge.
>
> **The High-Temp Hallucination Trap:** Avoid setting temperature above `1.2` for structured tasks (like returning JSON or writing code). The model will frequently fail to close brackets or hallucinate nonexistent syntax because formatting syntax tokens have low logits that get selected anyway.
>
> **Top-P is Better than Top-K:** In production, it is generally recommended to set `Top-P` (e.g. `0.9`) instead of static `Top-K`. Top-P adapts dynamically: if a word is highly specific (like a phone number), it restricts the pool. If a word is open-ended, it opens the pool.

---

## 📝 Jargon Buster

| Term | Simple Definition |
| :--- | :--- |
| **Logits** | The raw, unnormalized scores calculated by the model's final layers. |
| **Softmax** | A mathematical formula that maps a vector of values to probabilities summing to 1. |
| **Temperature** | A hyperparameter that controls the entropy (randomness) of model outputs. |
| **Top-K** | A filter that limits choices to the top $K$ highest-probability tokens. |
| **Top-P** | A filter that limits choices to tokens whose cumulative probability is $\le P$. |
| **Log Probabilities** | The logarithm of the probability of a token, useful for measuring model confidence. |

---

## 🏋️ Hands-On Challenges

Try editing the accompanying Jupyter notebook or write code in [`sampling_explorer.py`](./sampling_explorer.py) to solve this challenge:
1. **Determinism Verification Loop:** Run the same story-writing prompt 10 times at `temperature=0.0`. Count how many times the generated tokens match exactly. Repeat this test at `temperature=1.0`. Plot the number of identical words across both runs to show the decay in determinism.

---

## ◀ Navigation

**◀ Previous Lesson: [01: Tokenization in LLMs](../01_tokenization/README.md) | Main Page: [Curriculum Portal](../README.md) | Next Lesson: [03: Prompting Patterns ▶](../03_prompting_patterns/README.md)**
