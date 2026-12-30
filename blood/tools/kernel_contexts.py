"""Regression prompts independent of the three timed requests. No score or speed tolerance."""

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from kernel_replay import DEVICES, MODELS, check, prefix
from llama_benchmark import REFS, measure, serve

ARCHIVE = Path(__file__).with_name("kernel-0.6.contexts.json")
# Vector/matrix thresholds, 32- and 64-row tiles, KV page boundaries,
# physical batches, the recurrent model's extra four checkpoint tokens,
# the server batch limit, and the last 32 free positions in a 4096 context.
LENGTHS = (
    *range(1, 18),
    20,
    24,
    *range(31, 38),
    *range(63, 70),
    96,
    127,
    128,
    129,
    132,
    158,
    192,
    221,
    *range(252, 261),
    288,
    385,
    *range(508, 526),
    532,
    548,
    580,
    640,
    767,
    768,
    *range(1023, 1030),
    1536,
    *range(2047, 2054),
    3072,
    4064,
)
TEXT = {
    "france": "The capital of France is",
    "capital": "Quelle est la capitale du Japon ? Réponds en une phrase en français.",
    "python": "Write a Python function that returns all prime numbers less than n. Include a test for n = 30.\n\n```python\n",
    "rhyme": "Continue cette petite histoire en français. À midi, le chat est monté sur le toit pour",
    "list": "The following table shows the English and German words for numbers from one to ten.\n| English | German |\n|---|---|\n| one | eins |\n| two |",
    "translation": "Translate into French: A patient black cat is sitting beside the kitchen window.",
    "chinese": "用三句话描述秋天的景色。",
}
PROSE = (
    "On Tuesday morning, a group of engineers tested a new electric boat on a lake. "
    "Their instruments measured the current, water temperature and wind. "
    "The first trial started at sunrise, while the second took place under a cloudy sky. "
    "After the third trial, the captain walked along the shore, looking for a place to tie up the boat. "
    "A small yellow bird was perched on the branch of an oak tree. "
    "According to the logbook, the next day the crew planned to travel further north. "
)


def queries(ids):
    check(set(ids) == {"prose", *TEXT} and all(ids.values()), "invalid prompt set")
    base = ids["prose"]
    return {
        **{str(n): ((base * ((n + len(base) - 1) // len(base)))[:n], 32) for n in LENGTHS},
        **{name: (ids[name], 16 if name == "france" else 128) for name in TEXT},
    }


def read_contexts(path):
    archive = json.loads(path.read_text())
    check(set(archive) == set(MODELS.values()), "incomplete context models")
    tasks = {}
    for model, record in archive.items():
        check(set(record) == {"inputs", *DEVICES}, "incomplete device pair")
        prompts = queries(record["inputs"])
        for be in DEVICES:
            check(set(record[be]) == set(prompts), f"missing prompts for {model} {be}")
            for name, (ids, count) in prompts.items():
                tokens = record[be][name]
                check(len(tokens) == count, f"wrong output length for {name}")
                tasks[model, be, name] = ids, tokens
    return tasks


def graph_reference(path, backend):
    """Keep the original fixture for CPU and arbitrary files. Use the same-device
    llama-server result for the bundled Qwen graph checks on the identical prompt.
    """
    doc = json.loads(path.read_text())
    if path.resolve().parent == REFS.resolve() and path.stem in MODELS.values() and backend in DEVICES:
        ids, tokens = read_contexts(ARCHIVE)[path.stem, backend, "france"]
        check(ids == doc["prompt_ids"] and len(doc["full_ids"]) == len(ids) + len(tokens),
              "inconsistent short reference")
        return {"prompt_ids": ids, "full_ids": ids + tokens, "ignore_eos": True}
    return doc


def tokenize(binary, model):
    return {
        name: json.loads(
            subprocess.check_output([binary, "-m", model, "--tokenize", "-p", text], text=True, timeout=120)
        )
        for name, text in {"prose": PROSE, **TEXT}.items()
    }


def run(args, folder):
    records = {} if args.record else json.loads(args.archive.read_text())
    if not args.record:
        read_contexts(args.archive)
    for code, name in MODELS.items():
        model = getattr(args, code)
        ids = tokenize(args.blood, model)
        record = records.setdefault(name, {"inputs": ids})
        check(ids == record["inputs"], f"tokenization changed for {name}")
        for be in DEVICES:
            engines = ["llama.cpp"] if getattr(args, be) else []
            for engine in engines + ["4", "1"]:
                args.batch = engine
                log = folder / f"{name}-{be}-{engine}.log"
                with serve(args, model, be, engine, log) as port:
                    for case, (prompt, count) in queries(ids).items():
                        tokens, _ = measure(port, prompt, count)
                        if args.record and engine == "llama.cpp":
                            record.setdefault(be, {})[case] = tokens
                        ref = record[be][case]
                        check(
                            tokens == ref,
                            f"{name} {be} {engine} {case} first mismatch at {prefix(tokens, ref) + 1}",
                        )
                print(name, be, engine, "exact", len(record[be]), flush=True)
    if args.record:
        with args.record.open("x") as stream:
            json.dump(records, stream, separators=(",", ":"))
            stream.write("\n")
        read_contexts(args.record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument(
        "--record", type=Path, help="capture both official servers, then verify both batch modes"
    )
    for option in ("blood", *MODELS, *DEVICES):
        parser.add_argument("--" + option, type=Path)
    args = parser.parse_args()
    if args.record and not all(getattr(args, b) for b in DEVICES):
        parser.error("--record needs --cuda and --vulkan paths to llama-server")
    if not any([args.blood, *(getattr(args, b) for b in (*MODELS, *DEVICES))]):
        print(f"Checked {len(read_contexts(args.archive))} archived generations")
        return
    if not args.blood or not all(getattr(args, m) for m in MODELS):
        parser.error("live checks need --blood and all three models")
    with TemporaryDirectory() as folder:
        run(args, Path(folder))


if __name__ == "__main__":
    main()
