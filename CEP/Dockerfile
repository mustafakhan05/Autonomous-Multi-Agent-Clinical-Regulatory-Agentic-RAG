FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    gnupg \
    && rm -rf /var/lib/apt/lists/*

# Install Ollama for open-weights model runtime
# Ollama provides local LLM embedding and generation without API costs
RUN curl -fsSL https://ollama.com/install.sh | sh

# Copy project files
COPY . .

# Install Python dependencies
RUN pip install --no-cache-dir \
    sentence-transformers \
    faiss-cpu \
    numpy \
    rank-bm25 \
    cross-encoder \
    langgraph \
    langchain \
    langchain-community \
    streamlit \
    ragas \
    pydantic \
    beautifulsoup4 \
    pdfplumber \
    PyPDF2 \
    python-dotenv \
    matplotlib \
    seaborn

# Expose Ollama port
EXPOSE 11434

# Default command: start Ollama and then launch the Streamlit app
CMD ["ollama", "serve"] &
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.headless", "true", "--server.port", "8501"]