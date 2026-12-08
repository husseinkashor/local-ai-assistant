# Local AI Coding Assistant

A specialized local AI coding assistant powered by **Ollama** (`qwen2.5-coder:3b`) and a custom **Gradio** web interface. Everything runs locally on your machine with no external API calls.

## Project Structure

```text
.
├── app/
│   └── main.py          # Gradio + Ollama application
├── requirements.txt     # Python dependencies
└── README.md
```

## Setup

### 1. Install Ollama & Set Up the Model

Install [Ollama](https://ollama.com/) and pull the coding model:

```bash
ollama pull qwen2.5-coder:3b
```

(Optional) Create a custom configured model from [Modelfile](Modelfile):

```bash
ollama create my-coding-assistant -f Modelfile
```

Model name used by default in `app/main.py`: `qwen2.5-coder:3b` (override with `OLLAMA_MODEL=my-coding-assistant` or in the UI dropdown).

### 2. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the Application

```bash
python app/main.py
```

Then open `http://127.0.0.1:7860` in your browser.
