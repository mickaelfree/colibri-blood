"""Check Qwen tokenization and raw-text generation via two independent HTTP servers."""

import argparse
import http.client
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory

from kernel_benchmark import prefix
from kernel_replay import check
from llama_benchmark import DEVICES, MODELS, request, serve

# These prompts go to /completion verbatim. Starting with shared token IDs would
# hide normalization and pre-tokenization differences between the two engines.
PROMPTS = (
    "Quel est le pluriel de « cafe\u0301 » ? Réponse courte.",
    "Dans cette phrase, remplace le mot forêt par désert.\nLa forêt est verte.\n",
    "한글을 어떻게 읽나요?",
    "नमस्ते, कृपया एक छोटी कहानी सुनाएँ।",
    "Give the UTF-8 bytes for e\u0301 in uppercase hexadecimal.",
    "Distingue les formes 각 et 각 en deux phrases.",
    "What does this print?\nprint('a\\nb')\n",
    "مَرْحَبًا، ما عاصِمَةُ فَرَنْسا؟",
    "Les symboles 🧑🏽‍💻, 🇨🇦 et 1️⃣ représentent",
)


def samples():
    cases = [
        *PROMPTS, "", " ", "e\u0301 à\u0300", "각 안녕하세요", "टोकन संख्या १२३",
        "'ſx", "'şx", "k\u0898z", "🔎x\u20dd", "漢\U0002ebf0地", "\U0002ee5d\U0002ee5e",
        "n\u093fk", "I\u0307yi günler", "a\u200cb\u200dc\u200b", "? \n\t \r\n\r",
        "'m't'vE'RE'ſ", "a\r\n\r1234567890.b", "du\u00a0texte\u202f!", "a≠b ≈ 中文。",
        "  <|endoftext|>a<|im_start|>assistant\n", "१、2.3", "中\0文", "e\x1cfe\u2028o",
        "１２３, 3.14", "x" * 1024, "ab cd ef " * 140,
    ]
    atoms = list("abc-'dRST'sſş¿!?@#$/):😅,.1233\n\r\t   \0éÈ⃝ऑकिज्ञ乗安ß각각🇫🇷") + [
        "\u0301", "\u0308", "\u0300", "\u20dd", "\u2029", "\u0345", "\u202f", "\u00a0",
        "\u200b", "\u064e", "\U0002ebf0", "\u0898", "<|im_end|>", "<|endoftext|>", "<|im_start|>",
        "we're", "rE", "ve", "ll", "  ", " \t ", "ab", "12", "😀", "❤️", "l\u0301", "d\r\n", " x",
    ]
    rng = random.Random(631)
    cases.extend("".join(rng.choices(atoms, k=rng.randint(2, 28))) for _ in range(512))
    return list(dict.fromkeys(cases))


def tokenize(port, text, escape):
    body = {"content": text, "add_special": True, "parse_special": True}
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    try:
        data = json.dumps(body, ensure_ascii=escape).encode()
        conn.request("POST", "/tokenize", data, {"Content-Type": "application/json"})
        response = conn.getresponse()
        check(response.status == 200, f"tokenization failed ({response.status}) for {text!r}")
        return json.loads(response.read())["tokens"]
    finally:
        conn.close()


def complete(port, text, count):
    body = {
        "prompt": text, "n_predict": 64, "temperature": 0, "top_k": 1,
        "cache_prompt": False, "ignore_eos": True, "return_tokens": True, "stream": False,
    }
    answer = request(port, body)
    stats = answer["timings"]
    check(stats["cache_n"] == 0 and stats["prompt_n"] == count, f"unexpected prompt length for {text!r}")
    check(len(answer["tokens"]) == stats["predicted_n"] == 64, f"short generation for {text!r}")
    return answer["tokens"]


def compare(args, model, backend, folder, texts):
    tag = f"{model}-{backend}"
    inputs, outputs = {}, {}
    for engine, batch in (("llama.cpp", None), ("batch-4", 4), ("batch-1", 1)):
        args.batch = batch
        log = folder / f"{tag}-{engine}.log"
        with serve(args, getattr(args, model), backend, engine, log) as port:
            for i, text in enumerate(texts):
                ids = tokenize(port, text, escape=i % 2 == 0)
                if batch is None:
                    inputs[text] = ids
                elif ids != inputs[text]:
                    pos = prefix(ids, inputs[text]) + 1
                    raise ValueError(f"{tag} {engine} input ID {pos} differs for {text!r}")
                if text not in PROMPTS:
                    continue
                seq = complete(port, text, len(ids))
                if batch is None:
                    outputs[text] = seq
                elif seq != outputs[text]:
                    pos = prefix(seq, outputs[text]) + 1
                    raise ValueError(f"{tag} {engine} generated ID {pos} differs for {text!r}")
    print(tag, len(texts), "tokenizations and", len(PROMPTS), "generations exact in both modes", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("blood", *MODELS, *DEVICES):
        parser.add_argument("--" + option, type=Path, required=True)
    args = parser.parse_args()
    texts = samples()
    with TemporaryDirectory() as folder:
        for model in MODELS:
            for backend in DEVICES:
                compare(args, model, backend, Path(folder), texts)


if __name__ == "__main__":
    main()
