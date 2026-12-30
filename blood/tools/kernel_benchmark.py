"""Measure resident kernels with one server on the GPU at a time. Stdlib only."""
import argparse
import copy
import csv
import json
from pathlib import Path
from statistics import median

from llama_benchmark import DEVICES, FIELDS, MODELS, REFS, measure, serve

ENGINES = ("llama.cpp", "blood-0.5", "blood-0.6")
PROMPTS = ("dialog", "long", "series")


def prefix(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def compare(args, model, backend, writer, outputs):
    name = MODELS[model]
    tag = f"{name}-{backend}"
    prompts = {task: json.loads((REFS / f"{name}-{task}.json").read_text())["prompt_ids"]
               for task in args.prompts}
    tokens = {}
    rows = []
    # Reverse both orders in the second block to distribute warm-up drift.
    for block, order in enumerate((ENGINES, ENGINES[::-1])):
        for index, engine in enumerate(order):
            settings = copy.copy(args)
            settings.blood = args.previous if engine == ENGINES[1] else args.blood
            log = args.logs / f"{tag}-{engine}-{block}.log"
            with serve(settings, getattr(args, model), backend, engine, log) as port:
                for task in list(prompts)[::1 if block == 0 else -1]:
                    for i in range(args.repeats + 1):
                        seq, stats = measure(port, prompts[task], args.tokens)
                        if tokens.setdefault((task, engine), seq) != seq:
                            raise RuntimeError(f"Unstable output from {tag} {engine} {task}")
                        outputs[stats["ids_sha256"]] = seq
                        if i:
                            rows.append(dict(model=name, backend=backend, prompt=task, engine=engine,
                                             round=block*args.repeats + i, order=index+1,
                                             batch="" if engine == "llama.cpp" else args.batch, **stats))
            print(tag, engine, block + 1, "done", flush=True)
    for row in rows:
        task = row["prompt"]
        row["common_prefix"] = prefix(tokens[task, ENGINES[0]], tokens[task, row["engine"]])
        writer.writerow(row)
    ok = True
    for task, ids in prompts.items():
        ref, prev, new = (tokens[task, e] for e in ENGINES)
        record = {"prompt_ids": ids, "full_ids": ids + ref, "ignore_eos": True}
        (args.logs / f"{tag}-{task}.json").write_text(json.dumps(record) + "\n")
        rates = {e: median(r["decode_tps"] for r in rows if r["engine"] == e and r["prompt"] == task)
                 for e in ENGINES}
        print(tag, task, [round(v, 1) for v in rates.values()], "prefix", prefix(ref, new),
              "previous", prefix(prev, new), flush=True)
        candidate = rates[ENGINES[-1]]
        for engine in ENGINES[:-1]:
            if args.require_speed and candidate < rates[engine]:
                print(f"{tag} {task} slower than {engine} by {1 - candidate/rates[engine]:.2%}", flush=True)
                ok = False
        ok &= new == ref or (not args.require_match and new == prev)
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["previous", "blood", "output", "logs", *DEVICES, *MODELS]:
        parser.add_argument("--"+key, type=Path, required=key in ("previous", "blood", "output", "logs"))
    parser.add_argument("--repeats", type=int, default=3, help="measured repetitions in each of two blocks")
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--batch", type=int, choices=[1, 4], default=4)
    parser.add_argument("--prompts", nargs="+", choices=PROMPTS, default=PROMPTS)
    parser.add_argument("--require-speed", action="store_true",
                        help="require the median decode rate to match or exceed both baselines in every case")
    parser.add_argument("--require-match", action="store_true", help="exit 1 for any difference with llama.cpp")
    args = parser.parse_args()
    pairs = [(m, b) for m in MODELS for b in DEVICES if getattr(args, m) and getattr(args, b)]
    if not pairs or args.tokens < 2 or args.repeats < 1:
        parser.error("supply model and server paths, at least two tokens and one repetition")
    args.logs.mkdir(exist_ok=True, parents=True)
    outputs = {}
    ok = True
    with args.output.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        for model, backend in pairs:
            ok &= compare(args, model, backend, writer, outputs)
            out.flush()
            args.output.with_suffix(".tokens.json").write_text(json.dumps(outputs, sort_keys=True) + "\n")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
