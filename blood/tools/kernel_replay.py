"""Audit the recorded GPU runs. Optionally compare a new Blood build without llama.cpp."""
import argparse
import csv
import hashlib
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from kernel_benchmark import DEVICES, ENGINES, MODELS, PROMPTS, REFS, prefix


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read_runs(path):
    tokens = json.loads(path.with_suffix(".tokens.json").read_text())
    for key, seq in tokens.items():
        check(hashlib.sha256(json.dumps(seq).encode()).hexdigest() == key, "wrong token digest")
    runs, hashes = {}, {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["model"], row["backend"], row["prompt"], row["engine"]
            sha = row["ids_sha256"]
            seq = tokens[sha]
            check(hashes.setdefault(key, sha) == sha, f"unstable tokens for {key}")
            check(int(row["predicted_n"]) == len(seq) and int(row["cache_n"]) == 0, f"bad lengths for {key}")
            check(abs(1000 * (len(seq)-1) / float(row["predicted_ms"]) - float(row["decode_tps"])) < .001,
                  f"incorrect rate for {key}")
            rounds = runs.setdefault(key, {})
            number = int(row["round"])
            check(number not in rounds, f"duplicate round for {key}")
            rounds[number] = row
    check(bool(runs), "empty CSV")
    tasks = {}
    counts = {len(rounds) for rounds in runs.values()}
    check(len(counts) == 1 and next(iter(counts)) % 2 == 0, "uneven blocks")
    for key, rounds in runs.items():
        model, backend, prompt, engine = key
        check(model in MODELS.values() and backend in DEVICES and prompt in PROMPTS and engine in ENGINES,
              f"unknown test {key}")
        check(sorted(rounds) == list(range(1, len(rounds)+1)), f"missing rounds for {key}")
        task = key[:3]
        ids = json.loads((REFS / f"{model}-{prompt}.json").read_text())["prompt_ids"]
        ref = tokens[hashes[task + (ENGINES[0],)]]
        cur = tokens[hashes[key]]
        check(len(ref) == len(cur), f"unequal output lengths for {key}")
        for row in rounds.values():
            check(int(row["common_prefix"]) == prefix(ref, cur) and len(ids) == int(row["prompt_n"]),
                  f"invalid prefix or prompt for {key}")
        tasks[task] = (ids, *(tokens[hashes[task + (e,)]] for e in ENGINES))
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
    parser.add_argument("--csv", type=Path, default=Path(__file__).with_name("kernel-0.5.csv"))
    parser.add_argument("--blood", type=Path, help="re-run the supplied models with this executable")
    for name in MODELS:
        parser.add_argument("--"+name, type=Path)
    parser.add_argument("--devices", nargs="+", choices=DEVICES, default=list(DEVICES))
    parser.add_argument("--batch", type=int, choices=[1, 4], default=4)
    parser.add_argument("--require-match", action="store_true", help="fail on any difference with llama.cpp")
    args = parser.parse_args()
    models = {n: getattr(args, m) for m, n in MODELS.items() if getattr(args, m)}
    if bool(models) != bool(args.blood):
        parser.error("supply --blood and one or more GGUF paths together")
    exact = previous = count = 0
    for (model, backend, prompt), (ids, ref, old, recorded) in read_runs(args.csv).items():
        if backend not in args.devices or (models and model not in models):
            continue
        actual = replay(args.blood, models[model], backend, ids, ref, args.batch) if models else recorded
        print(model, backend, prompt, f"llama.cpp {prefix(actual, ref)}/{len(ref)}",
              f"0.4 {prefix(actual, old)}/{len(old)}", flush=True)
        check(actual == recorded or actual == ref, "regression relative to the recorded tokens")
        exact += actual == ref
        previous += actual == old
        count += 1
    check(count, "no matching tests")
    print(f"Identical to llama.cpp {exact}/{count}, identical to 0.4 {previous}/{count}")
    if args.require_match and exact != count:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
