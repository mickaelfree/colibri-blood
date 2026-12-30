"""Audit greedy token IDs and every binary32 logit. These probes are never benchmarked."""

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from kernel_contexts import read_contexts
from kernel_replay import DEVICES, MODELS, check, read_runs

TOOLS = Path(__file__).resolve().parent
PROJECT = TOOLS.parent
# The separate reference program passes C records by value. Pin its ABI
# to the two official Linux x86_64 release builds. Never link the engine
# or its tests against a local system copy of libllama.
LIBS = {
    "cuda": (
        "2b6c5e8b9d84641902ec722ea8435fb51b0636ce15d3502483275ee577cef651",
        "5e820654c8cb094f32273db95cf313b24980d8b53be4ccacf2ac2dc2981125e7",
        "c2ed5e5801407e4d6c80c28f2ebc5bd626454c6b4789e562c9701676ceebf93e",
        "4de69892cf9e8f2a1585a9c0ca0766572ff553053beadf92c975727633ed684c",
    ),
    "vulkan": (
        "8a164693781c8725da2cbb9f130b00d36997a10534e72637da8cf0a6277e6cc6",
        "3ea7cba36f5470e63480fd1ee5c41bb6694bda73606eda50ca5a223110076223",
        "39be94ed8874fd4a7a46eb5ce59ca47fac1988dc68b9291c957a380929289788",
        "2bda9a11104d53e70f18d204286fe2e89367219f05be5646149c268e82cb8b91",
    ),
}
KEYS = ("model", "backend", "prompt")
COLUMNS = (
    *KEYS,
    "model_sha256",
    "prompt_sha256",
    "tokens_sha256",
    "steps",
    "vocab",
    "llama_cpp_sha256",
    "blood_4_sha256",
    "blood_1_sha256",
)


def digest(path):
    hash_ = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            hash_.update(chunk)
    return hash_.hexdigest()


def ids_digest(ids):
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def compile_probe(project, entry):
    # Mark the temporary package root so that Blood keeps the DB outside it.
    subprocess.run(["git", "init", "-q", "."], cwd=project, check=True)
    env = dict(os.environ, BLOOD_DB=str(project.parent / (project.name + "-db")))
    for command in (["load", "."], ["check"], ["build", entry, "-o", "probe"]):
        subprocess.run(["blood", *command], cwd=project, check=True, env=env)


def build_engine(work, kernels, devices):
    here = work / "engine"
    here.mkdir()
    for path in [*PROJECT.glob("*.blood"), PROJECT / "package.lock"]:
        shutil.copyfile(path, here / path.name)
    for name in ("kernel-scores", "kernel-scores-main"):
        shutil.copyfile(TOOLS / (name + ".blood.in"), here / (name + ".blood"))
    compile_probe(here, "colibri.audit.main")
    if "cuda" in devices:
        shutil.copyfile(kernels / "colibri-cuda.fatbin", here / "colibri-cuda.fatbin")
    if "vulkan" in devices:
        shutil.copytree(kernels / "colibri-vulkan", here / "colibri-vulkan")
    return here


def build_reference(work, directory, backend):
    here = work / backend
    lib = here / "lib"
    lib.mkdir(parents=True)
    for path in (TOOLS / "reference").glob("*.blood.in"):
        shutil.copyfile(path, here / path.stem)
    names = ("llama", "ggml", "ggml-base", "ggml-" + backend)
    for name, sha in zip(names, LIBS[backend]):
        source = directory / f"lib{name}.so"
        check(digest(source) == sha, f"need the official b13810 library for {source}")
        if name != names[-1]:
            shutil.copyfile(source, lib / source.name)
    compile_probe(here, "reference.main")
    return here


def capture(here, args, cases, library=None):
    env = os.environ.copy()
    if library:
        env["LD_LIBRARY_PATH"] = str(library) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    inputs = [{"ids": ids, "steps": len(tokens)} for ids, tokens in cases.values()]
    (here / "requests.json").write_text(json.dumps(inputs))
    proc = subprocess.run(
        [here / "probe", *args], cwd=here, env=env, capture_output=True, check=False, text=True, timeout=1200
    )
    check(proc.returncode == 0, proc.stderr[-2500:])
    if library:
        check(f"using device {args[1]}" in proc.stderr, "wrong upstream device")
    lines = proc.stdout.splitlines()
    check(len(lines) == len(cases), "missing probe responses")
    results = {}
    for i, (key, (_, expected)) in enumerate(cases.items()):
        check(json.loads(lines[i]) == expected, f"{here.name} output differs from llama-server for {key}")
        path = here / f"scores-{i}.f32"
        words, rem = divmod(path.stat().st_size, 4 * len(expected))
        check(not rem and words > 0, "invalid binary32 output shape")
        results[key] = words, digest(path)
        path.unlink()
    return results


def read_audit(path, tasks):
    rows = {}
    weights = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = tuple(row[name] for name in KEYS)
            check(key not in rows and key in tasks, f"unexpected audit row {key}")
            inputs, tokens = tasks[key]
            check(len(tokens) == int(row["steps"]), f"bad sequence {key}")
            check(
                row["tokens_sha256"] == ids_digest(tokens) and row["prompt_sha256"] == ids_digest(inputs),
                f"wrong IDs for {key}",
            )
            check(
                weights.setdefault(key[0], row["model_sha256"]) == row["model_sha256"],
                f"inconsistent model {key}",
            )
            check(
                row["llama_cpp_sha256"] == row["blood_4_sha256"] == row["blood_1_sha256"],
                f"score mismatch for {key}",
            )
            check(
                int(row["vocab"]) == (248320 if key[0] == MODELS["q35"] else 151936),
                f"unexpected vocabulary {key}",
            )
            for name in ("model_sha256", "llama_cpp_sha256"):
                check(len(bytes.fromhex(row[name])) == 32, f"invalid SHA-256 for {key}")
            rows[key] = row
    check(set(rows) == set(tasks), "incomplete score file")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=TOOLS / "kernel-0.6.csv")
    parser.add_argument(
        "--contexts", type=Path, help="audit the longer independent cases instead of the speed CSV"
    )
    parser.add_argument("--scores", type=Path, help="override the archived score CSV")
    parser.add_argument("--kernels", type=Path, help="directory of compiled Blood GPU kernels")
    parser.add_argument("--devices", nargs="+", choices=DEVICES, default=list(DEVICES))
    for name in MODELS:
        parser.add_argument("--" + name, type=Path)
    for backend in DEVICES:
        parser.add_argument("--" + backend, type=Path, help="optional official b13810 library directory")
    parser.add_argument("--record", type=Path, help="write a new full audit from fresh reference runs")
    args = parser.parse_args()
    models = {n: getattr(args, m).resolve() for m, n in MODELS.items() if getattr(args, m)}
    libs = {b: getattr(args, b).resolve() for b in DEVICES if getattr(args, b)}
    if args.record and (len(models) != 3 or set(libs) != set(DEVICES) or set(args.devices) != set(DEVICES)):
        parser.error("--record requires all 3 models and both official library directories")
    if bool(models) != bool(args.kernels) or (libs and not models):
        parser.error("supply --kernels and at least one GGUF together for live checks")
    if args.contexts:
        tasks = read_contexts(args.contexts)
        scores = args.contexts.with_suffix(".scores.csv")
    else:
        runs = read_runs(args.csv, require_full=True)
        check(all(ref == cur for _, ref, _, cur in runs.values()), "recorded outputs differ from llama-server")
        tasks = {key: (ids, ref) for key, (ids, ref, _, _) in runs.items()}
        scores = args.csv.with_suffix(".scores.csv")
    previous = {} if args.record else read_audit(args.scores or scores, tasks)
    if not models:
        print(f"Checked {len(previous)} archived pairs of scores against token and prompt digests")
        return
    hashes = {name: digest(file) for name, file in models.items()}
    results = []
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        engine = build_engine(work, args.kernels.resolve(), args.devices)
        refs = {b: build_reference(work, libs[b], b) for b in libs if b in args.devices}
        for name, model in models.items():
            for be in args.devices:
                cases = {k: v for k, v in tasks.items() if k[:2] == (name, be)}
                if previous:
                    check(all(previous[k]["model_sha256"] == hashes[name] for k in cases), f"wrong GGUF {name}")
                if be in refs:
                    # The server checkpoints the last four tokens of the recurrent model separately.
                    tail = "4" if name == MODELS["q35"] else "0"
                    target = capture(refs[be], [libs[be], DEVICES[be], model, tail], cases, libs[be])
                else:
                    target = {k: (int(previous[k]["vocab"]), previous[k]["llama_cpp_sha256"]) for k in cases}
                actual = [capture(engine, [model, be, batch], cases) for batch in ("4", "1")]
                for key, (prompt, tokens) in cases.items():
                    vocab, ref = target[key]
                    for batch, batch_out in zip((4, 1), actual):
                        check(batch_out[key] == target[key], f"logits differ for {key}, batch {batch}")
                    row = dict(
                        zip(
                            COLUMNS,
                            [
                                *key,
                                hashes[name],
                                ids_digest(prompt),
                                ids_digest(tokens),
                                str(len(tokens)),
                                str(vocab),
                                ref,
                                *(a[key][1] for a in actual),
                            ],
                        )
                    )
                    check(not previous or previous[key] == row, f"archived scores differ for {key}")
                    results.append(row)
                print(name, be, f"exact for {len(cases)} cases in both modes", flush=True)
    if args.record:
        with args.record.open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=COLUMNS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(results)
        read_audit(args.record, tasks)
    print(f"Exact scores in {len(results)} cases")


if __name__ == "__main__":
    main()
