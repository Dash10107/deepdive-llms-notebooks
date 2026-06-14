FROM mcr.microsoft.com/devcontainers/python:3.10

# Install OS dependencies
RUN apt-get update && apt-get install -y \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install python dependencies for LLM notebooks
RUN pip install --no-cache-dir \
    google-generativeai \
    huggingface_hub \
    sentence-transformers \
    jupyter \
    ipykernel \
    numpy \
    pandas \
    matplotlib \
    seaborn \
    scikit-learn \
    scipy \
    tqdm
