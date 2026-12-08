"""Local AI Coding Assistant powered by Ollama and Gradio."""

from __future__ import annotations

import os
from typing import Generator

# Ensure local Gradio and Ollama requests bypass any system HTTP proxy.
for _proxy_var in ("NO_PROXY", "no_proxy"):
    existing = os.environ.get(_proxy_var, "")
    hosts = [h.strip() for h in existing.split(",") if h.strip()]
    for local_host in ("127.0.0.1", "localhost"):
        if local_host not in hosts:
            hosts.append(local_host)
    os.environ[_proxy_var] = ",".join(hosts)

import gradio as gr
import ollama

DEFAULT_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5-coder:3b")

DEFAULT_SYSTEM_PROMPT = (
    "You are a specialized local AI coding assistant. "
    "Write clean, well-structured, production-ready code with clear type hints, "
    "concise docstrings, edge-case handling, and a brief usage example when helpful."
)

EXAMPLE_PROMPTS = [
    "Write a Python function to validate an email address using regex, with type hints, a docstring, and example test cases.",
    "Write a Python function to perform binary search on a sorted list and return the target index or -1.",
    "Write a Python function to compute the nth Fibonacci number using memoization.",
]


def get_available_models() -> list[str]:
    """Return locally available Ollama model names, falling back to DEFAULT_MODEL."""
    try:
        response = ollama.list()
        models = [m.model for m in response.models if getattr(m, "model", None)]
        if DEFAULT_MODEL not in models:
            models.insert(0, DEFAULT_MODEL)
        return models
    except Exception:
        return [DEFAULT_MODEL]


def stream_response(
    message: str,
    history: list[dict[str, str]],
    model_name: str,
    system_prompt: str,
    temperature: float,
    max_tokens: int,
) -> Generator[tuple[str, list[dict[str, str]]], None, None]:
    """Stream a response from the local Ollama model and update Gradio chat history."""
    prompt = message.strip()
    if not prompt:
        yield "", history
        return

    updated_history = list(history) + [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": ""},
    ]
    yield "", updated_history

    messages: list[dict[str, str]] = []
    if system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt.strip()})

    for item in history:
        role = item.get("role")
        content = item.get("content")
        if role in ("user", "assistant") and isinstance(content, str):
            messages.append({"role": role, "content": content})

    messages.append({"role": "user", "content": prompt})

    try:
        stream = ollama.chat(
            model=model_name.strip() or DEFAULT_MODEL,
            messages=messages,
            stream=True,
            options={
                "temperature": float(temperature),
                "num_predict": int(max_tokens),
            },
        )

        partial_reply = ""
        for chunk in stream:
            token = chunk.get("message", {}).get("content", "")
            if token:
                partial_reply += token
                updated_history[-1]["content"] = partial_reply
                yield "", updated_history

        if not partial_reply:
            updated_history[-1]["content"] = "No response was returned by the model."
            yield "", updated_history

    except ollama.ResponseError as exc:
        updated_history[-1]["content"] = (
            f"Ollama error: {exc.error}\n\n"
            f"Make sure the model `{model_name}` is pulled (`ollama pull {model_name}`)."
        )
        yield "", updated_history
    except Exception as exc:
        updated_history[-1]["content"] = (
            f"Could not connect to local Ollama server: {exc}\n\n"
            "Make sure Ollama is running (`ollama serve`) and try again."
        )
        yield "", updated_history


def clear_chat() -> tuple[str, list[dict[str, str]]]:
    """Reset the prompt input and conversation history."""
    return "", []


def build_interface() -> gr.Blocks:
    """Construct and return the Gradio Blocks UI."""
    available_models = get_available_models()

    with gr.Blocks(title="Local AI Coding Assistant") as demo:
        gr.Markdown(
            f"# Local AI Coding Assistant\n"
            f"Running **100% locally** via Ollama (`{DEFAULT_MODEL}`) and Gradio."
        )

        chatbot = gr.Chatbot(
            label="Assistant",
            height=460,
        )

        with gr.Row():
            prompt_input = gr.Textbox(
                label="Prompt",
                placeholder="Ask me to write a Python function, explain code, or debug an issue...",
                lines=2,
                scale=5,
            )
            submit_btn = gr.Button("Generate", variant="primary", scale=1)
            clear_btn = gr.Button("Clear", variant="secondary", scale=1)

        gr.Examples(
            examples=EXAMPLE_PROMPTS,
            inputs=prompt_input,
            label="Example Prompts",
        )

        with gr.Accordion("Model & Generation Settings", open=False):
            model_dropdown = gr.Dropdown(
                choices=available_models,
                value=DEFAULT_MODEL,
                allow_custom_value=True,
                label="Ollama Model",
            )
            system_prompt_input = gr.Textbox(
                value=DEFAULT_SYSTEM_PROMPT,
                label="System Prompt",
                lines=3,
            )
            with gr.Row():
                temperature_slider = gr.Slider(
                    minimum=0.0,
                    maximum=1.0,
                    value=0.2,
                    step=0.05,
                    label="Temperature",
                )
                max_tokens_slider = gr.Slider(
                    minimum=128,
                    maximum=4096,
                    value=2048,
                    step=128,
                    label="Max Tokens (num_predict)",
                )

        inputs = [
            prompt_input,
            chatbot,
            model_dropdown,
            system_prompt_input,
            temperature_slider,
            max_tokens_slider,
        ]
        outputs = [prompt_input, chatbot]

        submit_btn.click(fn=stream_response, inputs=inputs, outputs=outputs)
        prompt_input.submit(fn=stream_response, inputs=inputs, outputs=outputs)
        clear_btn.click(fn=clear_chat, inputs=None, outputs=outputs)

    return demo


if __name__ == "__main__":
    app = build_interface()
    app.launch(server_name="127.0.0.1", server_port=7860)
