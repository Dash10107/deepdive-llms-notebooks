# ❓ Troubleshooting & FAQ

This guide answers common blockers, environment bugs, and configuration questions encountered when running the notebooks in this repository.

---

## 🔑 API Keys & Authentication

### Q1: Colab throws `ValueError: Google API Key not provided...`
**Symptom:** You run a cell and see an error saying the API key was not found.
**Solution:** 
1. Look at the left-hand sidebar in Google Colab and click the **Key (Secrets)** icon (🔑).
2. Create a new secret named exactly `GOOGLE_API_KEY`.
3. Paste your free key from [Google AI Studio](https://aistudio.google.com/) into the Value field.
4. **CRITICAL:** Toggle the switch to **"Grant notebook access"** for this key.
5. Re-run the authentication cell.

---

### Q2: Hugging Face tasks fail with unauthorized errors or 401 status code
**Symptom:** Downloading models or invoking HF APIs fails with permission errors.
**Solution:**
Some models or endpoints require you to supply a user access token.
1. Create a free account at [Hugging Face](https://huggingface.co/).
2. Go to **Settings $\to$ Access Tokens** and click **New Token** (select "Read" scope).
3. In Google Colab, add this token to your secrets panel as `HF_TOKEN` (granting access).
4. If running locally, define it in your shell:
   ```bash
   export HF_TOKEN="your_huggingface_token_here"
   ```

---

## ⚡ API Rate Limits & Quotas

### Q3: I see `HTTP 429: Resource exhausted / Too Many Requests`
**Symptom:** Gemini API returns a 429 error and stops generating text.
**Solution:**
Google AI Studio's free tier has a rate limit of **15 Requests Per Minute (RPM)** and **1 million tokens per minute (TPM)**.
- If you run recursive loops (like the ReAct loop in Lesson 9 or the Self-Consistency voters in Lesson 4), you can trigger this rate limit quickly.
- **Fix:** Add a small pause inside your Python loops:
  ```python
  import time
  # pause for 4 seconds between API calls to stay under 15 RPM
  time.sleep(4.0)
  ```

---

## 📦 Python & Dependency Installation

### Q4: I get `AttributeError: module 'google.generativeai' has no attribute 'X'`
**Symptom:** The SDK doesn't support a specific model call or feature.
**Solution:**
You have an outdated version of the SDK. In Jupyter or Colab, run:
```bash
pip install -U google-generativeai
```
Restart your Jupyter kernel or restart the Colab runtime (Runtime $\to$ Restart session) after updating to ensure Python loads the new version.

---

### Q5: Interactive widgets (e.g. Lesson 10) are blank or don't render
**Symptom:** In Lesson 10, the benchmarking UI dashboard displays text but no dropdowns or charts.
**Solution:**
The widgets require `ipywidgets` and matching extensions to render in Jupyter.
- **In Colab:** It is pre-installed. If it fails, reload the page.
- **In VS Code / Local Jupyter:** Install `ipywidgets`:
  ```bash
  pip install ipywidgets
  ```
  If you are running locally in VS Code, ensure you have the **Jupyter** extension installed and enabled, and restart VS Code.

---

## 🖥️ Local Hardware & CUDA Issues

### Q6: Running models locally is extremely slow or crashes with Out of Memory (OOM)
**Symptom:** Loading `sentence-transformers` or open-source models crashes your computer or hangs for minutes.
**Solution:**
By default, Python tries to run models on your CPU if CUDA (GPU support) is not configured.
1. Check if PyTorch can see your NVIDIA GPU:
   ```python
   import torch
   print(torch.cuda.is_available())
   ```
2. If it prints `False`, install the GPU-compiled version of PyTorch from the [official PyTorch website](https://pytorch.org/).
3. For large models, allocate layers to your RAM/Disk using `accelerate` (e.g. `device_map="auto"`).
4. If your system has low memory, use Google Colab (Option A) to leverage free cloud GPUs.

---

## 🤖 Model Fallback Configuration

### Q7: The notebook throws errors about model names (e.g., model not found)
**Symptom:** The API rejects model paths like `models/gemini-2.5-flash`.
**Solution:**
Model availability varies by region and API key access level.
- In our notebooks, we include fallback code to list all models available to your key and choose an active model.
- If you need to manually change the target model, edit the configuration variable at the top of the notebook:
  ```python
  # Fallback option if gemini-2.5-flash is not available:
  SELECTED_MODEL = 'gemini-1.5-flash-latest' 
  ```

---
**◀ Back to [Curriculum Portal](./README.md)**
