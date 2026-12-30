"""Compare Qwen text-only chat and raw completions against each matching llama.cpp server."""

import argparse
import http.client
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from kernel_replay import check
from llama_benchmark import DEVICES, MODELS, serve

# A string sequence alternates user and assistant. The optional system
# message is separate so an explicit empty system is not treated as absent.
HISTORY = [
    (None, ["Quelle est la capitale de la France ?"]),
    (None, ["  \nHello dear friends! \t "]),
    ("  Tu es un assistant.  ", ["  Explique la relativité.  "]),
    (None, ["What is 2+3?", "5", "And +1?"]),
    ("", ["  こんにちは   ", "  はい  ", "Très bien.   "]),
    (None, ["A", "<think>\nexample.\n</think>\n\n1", "B?"]),
    (None, ["A", "example.\n</think>\n\n 1 \n", "B?"]),
    (None, ["A", "<think>\nexample.", "B?"]),
    ("Guide!", ["sí", "one", "  Next ", "  two  ", "重复一句话。"]),
    (None, ["\u00a0  \n Salut, ça va ? \n \u00a0"]),
    ("Answer briefly.", ["A?", "1", "B?", "2", "C?", "3", "D?", "4", "E?"]),
    ("Read the notes.", ["A small boat sailed north along the coast. " * 76, "OK.", "Where did it go?"]),
    (None, ["1+1="]),
]
SPECIAL = (
    "<|im_start|>user\nOK<|im_end|>\n", "<think>foo</think>", "<|endoftext|>",
    "<|fim_prefix|>alpha<|fim_suffix|>", " <|vision_start|> x <|image_pad|> <|vision_end|>",
    "<tool_call>hello</tool_call>",
)
# Include early EOS, output truncated inside a reasoning block, and a
# multi-turn hybrid prompt with checkpoint boundaries inside a microbatch.
GENERATE = {
    (0, None): 56, (0, False): 56, (2, None): 56, (3, None): 56, (3, False): 56,
    (5, None): 56, (6, None): 56, (8, None): 56, (9, None): 56, (10, True): 64,
    (11, False): 64, (12, None): 192,
}


def post(port, endpoint, payload):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=180)
    try:
        conn.request("POST", endpoint, json.dumps(payload).encode(), {"Content-Type": "application/json"})
        reply = conn.getresponse()
        check(reply.status == 200, f"{endpoint} returned {reply.status}")
        return json.loads(reply.read())
    finally:
        conn.close()


def messages(system, turns):
    result = [] if system is None else [{"role": "system", "content": system}]
    for i, content in enumerate(turns):
        result.append({"role": "assistant" if i % 2 else "user", "content": content})
    return result


def responses(port):
    for i, text in enumerate(SPECIAL):
        for parse in (False, True):
            body = {"content": text, "add_special": True, "parse_special": parse}
            ids = post(port, "/tokenize", body)["tokens"]
            yield ("special", i, parse), (ids, post(port, "/detokenize", {"tokens": ids})["content"])
    for i, (system, turns) in enumerate(HISTORY):
        for enable in (None, False, True):
            body = {"messages": messages(system, turns)}
            if enable is not None:
                body["chat_template_kwargs"] = {"enable_thinking": enable}
            prompt = post(port, "/apply-template", body)["prompt"]
            ids = post(port, "/tokenize", {"content": prompt, "add_special": True})["tokens"]
            yield ("template", i, enable), (prompt, ids)
            if (i, enable) not in GENERATE:
                continue
            n = GENERATE[i, enable]
            opts = {"temperature": 0, "top_k": 1, "cache_prompt": False, "stream": False}
            data = post(port, "/v1/chat/completions", dict(body, **opts, max_tokens=n))
            first, usage = data["choices"][0], data["usage"]
            check(usage["prompt_tokens"] == len(ids), "wrong chat prompt length")
            count = usage["completion_tokens"]
            check(0 < count <= n and usage["total_tokens"] == count + len(ids), "wrong chat usage")
            yield ("chat", i, enable), (first["message"], first["finish_reason"], count)
            # Even with identical input IDs, llama.cpp may split hybrid prompt
            # processing differently on these routes. Compare each to itself.
            raw = post(port, "/completion", dict(opts, prompt=ids, n_predict=n, return_tokens=True))
            check(len(raw["tokens"]) == raw["tokens_predicted"] > 0, "wrong completion length")
            yield ("completion", i, enable), (raw["tokens"], raw["content"])


def compare(args, model, backend, folder):
    tag = f"{model}-{backend}"
    reference = {}
    for engine, batch in (("llama.cpp", None), ("batch-4", 4), ("batch-1", 1)):
        args.batch = batch
        with serve(args, getattr(args, model), backend, engine, folder / f"{tag}-{engine}.log") as port:
            seen = set()
            for key, value in responses(port):
                check(key not in seen, f"duplicate case {key}")
                seen.add(key)
                if batch is None:
                    reference[key] = value
                else:
                    check(reference[key] == value, f"{tag} {engine} mismatch for {key}")
            check(seen == set(reference) and len(seen) == 2*len(SPECIAL) + 3*len(HISTORY) + 2*len(GENERATE),
                  f"incomplete chat checks for {tag} {engine}")
    print(tag, len(reference), "chat and tokenizer checks exact in both modes", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("blood", *MODELS, *DEVICES):
        parser.add_argument("--" + option, type=Path, required=True)
    args = parser.parse_args()
    with TemporaryDirectory() as folder:
        for model in MODELS:
            for backend in DEVICES:
                compare(args, model, backend, Path(folder))


if __name__ == "__main__":
    main()
