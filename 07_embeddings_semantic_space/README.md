# 🔗 Lesson 7: Embeddings & Semantic Space

<p align="center"><img src="../assets/track2_memory.png" alt="Track 2: Memory & Search Space" width="100%" /></p>

<p align="center"><b>Jump to:</b> <a href="#-the-analogy-the-city-climate-map">Analogy</a> | <a href="#-deep-dive-theory">Theory</a> | <a href="#-semantic-space-proximity">Semantic Space</a> | <a href="#-step-by-step-notebook-walkthrough">Walkthrough</a> | <a href="#-interactive-cli-execution">CLI Run</a> | <a href="#-gotchas--developer-tips">Tips</a> | <a href="#-jargon-buster">Jargon Buster</a> | <a href="#-hands-on-challenges">Challenges</a></p>

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dash10107/deepdive-llms-notebooks/blob/main/07_embeddings_semantic_space/Embeddings_And_Semantic_Space.ipynb)

How does a computer understand that `"dog"` and `"puppy"` are closely related, while `"dog"` and `"automobile"` are completely different? It projects the meaning of words into a high-dimensional mathematical space using **Embeddings**. In this lesson, we explore semantic spaces, generate sentence embeddings, and implement cosine similarity from scratch.

---

## 💡 The Analogy: The City Climate Map

Imagine a map of the world. Each city is represented by its coordinates: Latitude and Longitude.
- If two cities are close on the map (like Seattle and Vancouver), they are geographically near each other and probably share a similar climate.
- If you represent cities not just by 2 coordinates, but by **384 coordinates** (representing average temperature, humidity, language spoken, elevation, etc.), you get a highly detailed map of characteristics.
- In this high-dimensional map, Seattle and Vancouver will be extremely close. Seattle and Miami will be far apart, even though they are both in the US, because their climates are completely different.

An **Embedding Model** does exactly this: it takes a sentence and maps it to coordinates (e.g., 384 coordinates). Similar sentences end up close together in this mathematical space.

---

## 📖 Deep-Dive Theory

### 1. Vector Embeddings
An embedding model converts text into a dense array of floating-point numbers (a vector). For instance, the SentenceTransformers model `all-MiniLM-L6-v2` converts any text into a vector of size $384$. Each position in this vector represents a semantic concept dimension learned during training.

### 2. Cosine Similarity Calculation
To measure how close two vectors $\mathbf{A}$ and $\mathbf{B}$ are, we do not calculate the distance in a straight line (Euclidean distance), because long sentences have larger vector lengths. Instead, we calculate the **angle** between the two vectors. This is **Cosine Similarity**:

$$\text{Cosine Similarity} = \cos(\theta) = \frac{\mathbf{A} \cdot \mathbf{B}}{\|\mathbf{A}\| \|\mathbf{B}\|} = \frac{\sum_{i=1}^n A_i B_i}{\sqrt{\sum_{i=1}^n A_i^2} \sqrt{\sum_{i=1}^n B_i^2}}$$

- **1.0:** The vectors are pointing in the exact same direction (semantically identical).
- **0.0:** The vectors are orthogonal (completely unrelated concepts).
- **-1.0:** The vectors point in opposite directions.

<details>
<summary>🧮 Click to view cosine similarity step-by-step vector arithmetic...</summary>

#### 🧮 Cosine Similarity Vector Arithmetic Example
Let's calculate the Cosine Similarity between two small 3-dimensional vectors representing sentences:
- Vector $\mathbf{A} = [0.8, 0.1, -0.3]$
- Vector $\mathbf{B} = [0.6, -0.2, 0.4]$

1. **Calculate the Dot Product ($\mathbf{A} \cdot \mathbf{B}$):**
   Multiply corresponding components and sum them:
   $$\mathbf{A} \cdot \mathbf{B} = (0.8 \times 0.6) + (0.1 \times -0.2) + (-0.3 \times 0.4)$$
   $$\mathbf{A} \cdot \mathbf{B} = 0.48 - 0.02 - 0.12 = 0.34$$

2. **Calculate the Magnitude/Norm of Vector $\mathbf{A}$ ($\|\mathbf{A}\|$):**
   Square each element, sum them, and take the square root:
   $$\|\mathbf{A}\| = \sqrt{0.8^2 + 0.1^2 + (-0.3)^2} = \sqrt{0.64 + 0.01 + 0.09} = \sqrt{0.74} \approx 0.8602$$

3. **Calculate the Magnitude/Norm of Vector $\mathbf{B}$ ($\|\mathbf{B}\|$):**
   $$\|\mathbf{B}\| = \sqrt{0.6^2 + (-0.2)^2 + 0.4^2} = \sqrt{0.36 + 0.04 + 0.16} = \sqrt{0.56} \approx 0.7483$$

4. **Compute the Cosine Similarity:**
   Divide the dot product by the product of the magnitudes:
   $$\text{Cosine Similarity} = \frac{\mathbf{A} \cdot \mathbf{B}}{\|\mathbf{A}\| \|\mathbf{B}\|} \approx \frac{0.34}{0.8602 \times 0.7483} \approx \frac{0.34}{0.6437} \approx \mathbf{0.5282}$$
   *Result:* A score of $0.5282$ indicates a moderate conceptual correlation in semantic space.
</details>

---

## 🗺️ Semantic Space Proximity

This diagram shows how PCA (Principal Component Analysis) groups sentences in 2D space:

```mermaid
graph TD
    subgraph "Animal Cluster (Top-Left)"
        A["🐶 'The puppy runs in the yard'"] --- B["🐱 'A kitten plays with yarn'"]
    end
    
    subgraph "Tech Cluster (Bottom-Left)"
        C["💻 'Deploy code to cloud servers'"] --- D["🐍 'Python scripting for data pipelines'"]
    end

    subgraph "Transport Cluster (Right)"
        E["🚗 'The sedan has a flat tire'"] --- F["🚲 'Riding a bike down the hill'"]
    end

    A -.-|Similarity: 0.12| C
    C -.-|Similarity: 0.08| E
    A -.-|Similarity: 0.15| E

    style A fill:#1a1a2e,stroke:#2a9d8f,stroke-width:1px,color:#fff
    style B fill:#1a1a2e,stroke:#2a9d8f,stroke-width:1px,color:#fff
    style C fill:#162447,stroke:#0f4c75,stroke-width:1px,color:#fff
    style D fill:#162447,stroke:#0f4c75,stroke-width:1px,color:#fff
    style E fill:#1b1a17,stroke:#f0a500,stroke-width:1px,color:#fff
    style F fill:#1b1a17,stroke:#f0a500,stroke-width:1px,color:#fff
```

---

## 💻 Step-by-Step Notebook Walkthrough

In [`Embeddings_And_Semantic_Space.ipynb`](./Embeddings_And_Semantic_Space.ipynb), we walk through the following exercises:

1. **Model Loading:** Importing `sentence-transformers` and downloading the `all-MiniLM-L6-v2` model locally.
2. **Experiment 1: String to Vector Conversion:** Encoding sentences to view the raw array shape ($384$ floats).
3. **Experiment 2: Cosine Similarity Calculator:** Coding the cosine similarity formula in pure Python using `numpy` dot products and norm divisions. We verify similarity rankings for various inputs.
4. **Experiment 3: Embedding Visualization:** Encoding a list of 15 sentences across three categories (animals, computers, cars). We use `scikit-learn`'s PCA algorithm to compress 384 dimensions into 2 dimensions and plot them on a scatter chart, seeing the categories separate into clear clusters.

---

## 🕹️ Interactive CLI Execution

<details>
<summary>💻 Click to view interactive CLI run output example...</summary>

To run the semantic similarity checker directly in your terminal:
```bash
python 07_embeddings_semantic_space/similarity_checker.py
```
This utility loads the local `all-MiniLM-L6-v2` model, prompts you for two sentences, and outputs their vector coordinates and similarity metrics.
</details>

---

## ⚠️ Gotchas & Developer Tips

> [!WARNING]
> **Sentence Length Degradation:** Simple embedding models (like MiniLM) are trained for short texts (sentences or paragraphs). If you feed an entire 20-page document into a single embedding, the vector will become "diluted," and similarity search will fail. Use chunking (Lesson 8) to embed smaller, focused segments.
>
> **Task-Specific Models:** Not all embedding models are built equal. Some are optimized for search (bi-encoders), some for clustering, and some for code. Check the MTEB (Massive Text Embedding Benchmark) leaderboard on Hugging Face to pick the best model for your specific task.
>
> **The Dot Product Shortcut:** If your embedding vectors are **normalized** (their length/magnitude is exactly 1), you do not need to run the full cosine similarity formula (which involves expensive square root divisions). The Cosine Similarity simply equals the **Dot Product** ($\mathbf{A} \cdot \mathbf{B}$), which runs much faster.

---

## 📝 Jargon Buster

| Term | Simple Definition |
| :--- | :--- |
| **Vector** | A list of numbers representing coordinates in space. |
| **Embedding Model** | A neural network that translates text meaning into vector coordinates. |
| **Cosine Similarity** | A metric that measures the angle between two vectors (range: -1 to 1). |
| **Dot Product** | An algebraic operation that multiplies matching coordinates and sums the result. |
| **PCA** | Principal Component Analysis, an algorithm that reduces vector dimensions for graphing. |

---

## 🏋️ Hands-On Challenges

Try editing the accompanying Jupyter notebook or write code in [`similarity_checker.py`](./similarity_checker.py) to solve this challenge:
1. **Semantic Search Ranking:** Modify [`similarity_checker.py`](./similarity_checker.py) to accept 5 database sentences. Prompt the user for a query, embed it, rank the database sentences by Cosine Similarity, and display the sorted rank outcomes with scores.

---

## ◀ Navigation

**◀ Previous Lesson: [06: Memory Systems](../06_memory_systems/README.md) | Main Page: [Curriculum Portal](../README.md) | Next Lesson: [08: Retrieval Augmented Generation (RAG) ▶](../08_retrieval_augmented_generation/README.md)**
