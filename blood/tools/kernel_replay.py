"""Audit the recorded GPU runs. Optionally compare a new Blood build without llama.cpp."""
import argparse
import csv
import hashlib
import json
import math
import subprocess
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from kernel_benchmark import DEVICES, ENGINES, MODELS, PROMPTS, REFS, prefix


def check(ok, message):
    if not ok:
        raise ValueError(message)


def revisions(runs):
    # Retain support for the published 0.4 versus 0.5 archive.
    names = {key[3] for key in runs}
    for engines in (ENGINES, ("llama.cpp", "blood-0.4", "blood-0.5")):
        if names == set(engines):
            return engines
    raise ValueError(f"unknown engines {sorted(names)}")


def read_runs(path, *, require_speed=False, require_full=False, medians=None):
    tokens = json.loads(path.with_suffix(".tokens.json").read_text())
    for key, seq in tokens.items():
        check(len(seq) > 1 and all(type(t) is int and t >= 0 for t in seq), "invalid token IDs")
        check(hashlib.sha256(json.dumps(seq).encode()).hexdigest() == key, "wrong token digest")
    runs, hashes = {}, {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["model"], row["backend"], row["prompt"], row["engine"]
            sha = row["ids_sha256"]
            seq = tokens[sha]
            check(hashes.setdefault(key, sha) == sha, f"unstable tokens for {key}")
            check(int(row["predicted_n"]) == len(seq) and int(row["cache_n"]) == 0, f"bad lengths for {key}")
            for name in ("prompt_ms", "predicted_ms", "wall_ms", "decode_tps"):
                value = float(row[name])
                check(math.isfinite(value) and value > 0, f"invalid {name} for {key}")
            check(abs(1000 * (len(seq)-1) / float(row["predicted_ms"]) - float(row["decode_tps"])) < .001,
                  f"incorrect rate for {key}")
            rounds = runs.setdefault(key, {})
            number = int(row["round"])
            check(number not in rounds, f"duplicate round for {key}")
            rounds[number] = row
    check(bool(runs), "empty CSV")
    engines = revisions(runs)
    tasks = {}
    counts = {len(rounds) for rounds in runs.values()}
    check(len(counts) == 1 and next(iter(counts)) % 2 == 0, "uneven blocks")
    batches = {r["batch"] for key, rounds in runs.items() if key[3] != engines[0] for r in rounds.values()}
    check(batches in ({"1"}, {"4"}), "inconsistent Blood batch sizes")
    for key, rounds in runs.items():
        model, backend, prompt, engine = key
        check(model in MODELS.values() and backend in DEVICES and prompt in PROMPTS and engine in engines,
              f"unknown test {key}")
        check(sorted(rounds) == list(range(1, len(rounds)+1)), f"missing rounds for {key}")
        task = key[:3]
        ids = json.loads((REFS / f"{model}-{prompt}.json").read_text())["prompt_ids"]
        ref = tokens[hashes[task + (engines[0],)]]
        cur = tokens[hashes[key]]
        check(len(ref) == len(cur), f"unequal output lengths for {key}")
        for number, row in rounds.items():
            order = engines if number <= len(rounds) // 2 else engines[::-1]
            check(int(row["order"]) == order.index(engine) + 1, f"wrong block order for {key}")
            check(int(row["common_prefix"]) == prefix(ref, cur) and len(ids) == int(row["prompt_n"]),
                  f"invalid prefix or prompt for {key}")
        tasks[task] = (ids, *(tokens[hashes[task + (e,)]] for e in engines))
    if require_full:
        expected = {(m, b, p) for m in MODELS.values() for b in DEVICES for p in PROMPTS}
        check(set(tasks) == expected, "incomplete Qwen grid")
        check(all(len(x[1]) == 128 for x in tasks.values()), "need 128 tokens per case")
    if require_speed or medians is not None:
        for task in tasks:
            rates = {e: median(float(row["decode_tps"]) for row in runs[(*task, e)].values()) for e in engines}
            if require_speed:
                new = rates[engines[-1]]
                for e in engines[:-1]:
                    check(new >= rates[e], f"slower than {e} on {task} ({new:.2f} < {rates[e]:.2f})")
            if medians is not None:
                medians[task] = rates
    return tasks


def replay(executable, model, backend, ids, expected, batch):
    with TemporaryDirectory() as tmp:
        ref = Path(tmp) / "expected.json"
        ref.write_text(json.dumps({"prompt_ids": ids, "full_ids": ids + expected, "ignore_eos": True}))
        cmd = [executable.resolve(), "-m", model.resolve(), "-c", "4096", "--backend", backend,
               "--graph", "on", "--batch", str(batch), "--verify", ref]
        proc = subprocess.run(cmd, text=True, capture_output=True, check=False, timeout=180)
        check(proc.returncode in (0, 1), proc.stderr)
        actual = json.loads(proc.stdout)
        check(len(actual) == len(expected), "wrong output length")
        check(proc.returncode == int(actual != expected), "wrong verification status")
        if actual != expected:
            pos = prefix(actual, expected)
            check(f"First difference at token {pos+1}, expected {expected[pos]}, got {actual[pos]}" in proc.stderr,
                  "wrong verification diagnostic")
        return actual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=Path(__file__).with_name("kernel-0.6.csv"))
    parser.add_argument("--blood", type=Path, help="re-run the supplied models with this executable")
    for name in MODELS:
        parser.add_argument("--"+name, type=Path)
    parser.add_argument("--devices", nargs="+", choices=DEVICES, default=list(DEVICES))
    parser.add_argument("--batch", type=int, choices=[1, 4], default=4)
    parser.add_argument("--require-speed", action="store_true",
                        help="check the CSV median decode rate against llama.cpp and the previous Blood build")
    parser.add_argument("--show-speed", action="store_true",
                        help="show recorded median tokens/s and gains from the CSV, without timing the replay")
    parser.add_argument("--require-full", action="store_true", help="require the complete 18-case, 128-token grid")
    parser.add_argument("--require-match", action="store_true", help="fail on any difference with llama.cpp")
    args = parser.parse_args()
    models = {n: getattr(args, m) for m, n in MODELS.items() if getattr(args, m)}
    if bool(models) != bool(args.blood):
        parser.error("supply --blood and one or more GGUF paths together")
    exact = previous = count = 0
    medians = {} if args.show_speed else None
    tasks = read_runs(args.csv, require_speed=args.require_speed, require_full=args.require_full, medians=medians)
    for (model, backend, prompt), (ids, ref, old, recorded) in tasks.items():
        if backend not in args.devices or (models and model not in models):
            continue
        actual = replay(args.blood, models[model], backend, ids, ref, args.batch) if models else recorded
        print(model, backend, prompt, f"llama.cpp {prefix(actual, ref)}/{len(ref)}",
              f"previous {prefix(actual, old)}/{len(old)}", flush=True)
        if medians is not None:
            rates = medians[model, backend, prompt]
            baseline, previous_rate, current = rates.values()
            print("  CSV tok/s", "  ".join(f"{e} {r:.1f}" for e, r in rates.items()),
                  f"  vs llama.cpp {current / baseline - 1:+.1%}",
                  f"  vs previous {current / previous_rate - 1:+.1%}")
        check(actual == recorded or actual == ref, "regression relative to the recorded tokens")
        exact += actual == ref
        previous += actual == old
        count += 1
    check(count, "no matching tests")
    check(not args.require_full or count == len(tasks), "incomplete replay selection")
    print(f"Identical to llama.cpp {exact}/{count}, identical to previous Blood {previous}/{count}")
    if args.require_match and exact != count:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
