# Contributing to Understanding LLMs (Deep Dive)

First off, thank you for taking the time to contribute! It's people like you who make this educational resource awesome for everyone.

Here is a set of guidelines to follow when submitting contributions.

## How Can I Contribute?

### 1. Reporting Bugs
- Check the issues list to ensure the bug hasn't already been reported.
- If it hasn't, open a new issue using our **Bug Report** template.
- Specify which notebook the issue occurred in and include clear reproduction steps.

### 2. Suggesting Enhancements / New Lessons
- Open a new issue using the **Feature Request** template.
- Explain what concept you'd like to teach or expand upon.

### 3. Submitting Pull Requests
- Fork the repository and create your branch from `main`.
- If you're editing notebook code, **make sure to clear all cell outputs before committing** (this keeps the `.ipynb` file sizes small and clean in git diffs).
- Verify that your changes run from start to finish without error.
- Run the relative link validation script locally to ensure you haven't introduced any broken paths:
  ```bash
  python scripts/verify_links.py
  ```
- **IMPORTANT**: Never commit API keys or passwords. Use environment variables or prompt inputs (like Colab `userdata` or `os.getenv`).

## Notebook Guidelines & Best Practices

To maintain the high quality of this course, all notebooks should follow these guidelines:
1. **Explain the Theory First:** Provide a concise explanation of *why* the concept is important before showing the code.
2. **Minimize External Frameworks:** Avoid high-level abstraction wrappers like LangChain or LlamaIndex. Implement pipelines (like memory or RAG retrieval) using raw Python and standard SDKs (e.g. `google-generativeai` or `sentence-transformers`) so the user learns how they actually work.
3. **Add Subtasks:** Break down code cells into clear steps.
4. **Keep it Interactive:** Include sample experiments (e.g., changing parameters, inputs) that the reader can try.

## Code of Conduct
Please review and follow our [Code of Conduct](CODE_OF_CONDUCT.md) in all community interactions.
