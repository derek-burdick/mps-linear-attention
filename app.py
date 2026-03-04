import mps_linear_attn
import torch
import gradio as gr
from transformers import Qwen3_5ForConditionalGeneration, AutoTokenizer, TextIteratorStreamer
from threading import Thread

MODEL_PATH = "../Qwen3.5-0.8B"

print("Loading model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
model = Qwen3_5ForConditionalGeneration.from_pretrained(
    MODEL_PATH, trust_remote_code=True, dtype=torch.float16
).to("mps")
print("Model loaded!")

# Warmup
inputs = tokenizer("Hello", return_tensors="pt").to("mps")
model.generate(**inputs, max_new_tokens=5, do_sample=False)
torch.mps.synchronize()
print("Warmup done!")


def chat(message, history, max_tokens):
    messages = []
    for msg in history:
        messages.append({"role": msg["role"], "content": msg["content"]})
    messages.append({"role": "user", "content": message})

    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to("mps")

    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

    gen_kwargs = dict(
        **inputs,
        max_new_tokens=int(max_tokens),
        do_sample=True,
        temperature=0.7,
        top_p=0.9,
        streamer=streamer,
    )

    thread = Thread(target=model.generate, kwargs=gen_kwargs)
    thread.start()

    response = ""
    for token in streamer:
        response += token
        yield response

    thread.join()


demo = gr.ChatInterface(
    fn=chat,
    title="Qwen3.5-0.8B on MPS",
    description="Running on Apple Silicon with Metal kernels (mps-linear-attn)",
    type="messages",
    additional_inputs=[
        gr.Slider(128, 4096, value=2048, step=128, label="Max tokens"),
    ],
)

if __name__ == "__main__":
    demo.launch(server_port=7870)
