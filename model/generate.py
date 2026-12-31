# greedy text generation with Qwen3, plus a small command line entry point
import argparse

import mlx.core as mx
from transformers import AutoTokenizer
from loader import download, load_eos_ids, load_qwen3


def generate(model, tokenizer, prompt, eos_ids, max_new_tokens=32):
    # greedy decoding with no KV cache: every step reruns the whole sequence
    # stops at any token in eos_ids
    # returns (text, ids) for the new tokens only; the stop token is left out
    ids = tokenizer.encode(prompt)  # raw prompt, no chat template
    if not ids:
        raise ValueError("prompt is empty")
    new_ids = []

    for _ in range(max_new_tokens):
        logits = model(mx.array([ids + new_ids]))  # (1, seq, vocab_size)
        token = mx.argmax(logits[0, -1])  # the last position predicts the next token
        mx.eval(token)  # step boundary: the forward pass actually runs here

        token = token.item()
        if token in eos_ids:
            break
        new_ids.append(token)

    return tokenizer.decode(new_ids), new_ids


if __name__ == "__main__":
    # .venv/bin/python model/generate.py "The capital of France is"
    parser = argparse.ArgumentParser()
    parser.add_argument("prompt")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    args = parser.parse_args()

    path = download()
    text, ids = generate(
        load_qwen3(path),
        AutoTokenizer.from_pretrained(path),
        args.prompt,
        load_eos_ids(path),
        args.max_new_tokens,
    )
    print(args.prompt + text)
    print("token ids:", ids)
