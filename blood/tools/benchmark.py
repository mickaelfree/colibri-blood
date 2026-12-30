"""Chronométrer Colibri C et Blood en alternance, avec contrôle des tokens."""
import argparse
import json
import mmap
from contextlib import ExitStack
import os
from pathlib import Path
import re
import statistics
import subprocess
import time

C = Path(__file__).resolve().parents[2] / "c"


def warm(stack, folder):
    # Hold read-only mappings of all the very same files for the duration
    # of each run. The OS may still reclaim pages when short on memory.
    for path in ([folder] if folder.is_file() else sorted(folder.glob("*.safetensors"))):
        with path.open("rb") as source:
            view = stack.enter_context(mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ))
        _ = view[::mmap.PAGESIZE]


def measure(args, label, reference, path):
    config = {k: v for k, v in os.environ.items()
              if not k.startswith("COLI_") and k not in ("DUMP", "MODEL", "TINY", "REF", "BIN")}
    config.update(SNAP=str(args.model), KV16="0", IDOT="0", OMP_NUM_THREADS=str(args.threads),
                  COLI_NO_OMP_TUNE="1")
    if label.startswith("c-"):
        command = [args.cpu if label == "c-cpu" else args.gpu, str(args.cache), "4" if args.qwen else "8", args.ref]
        if label.startswith("c-vulkan"):
            config.update(COLI_VULKAN="1", COLI_VK_KV16="0")
            if label == "c-vulkan-dense":
                config.update(COLI_VK_TIER="0", COLI_VK_CHAIN="0")
        if label == "c-cuda":
            config.update(COLI_CUDA="1")
    else:
        command = [args.binary, "verify", args.model, args.ref, "--stats", "--backend", label]
        if args.qwen and args.graph != "auto" and label != "cpu":
            command += ["--graph", args.graph]
        if not args.qwen:
            command += ["--cache", str(args.cache)]
    before = time.monotonic()
    proc = subprocess.run(command, cwd=command[0].parent, capture_output=True,
                          text=True, env=config, timeout=600)
    elapsed = time.monotonic() - before
    log = proc.stderr + "\n" + proc.stdout
    if path:
        path.write_text(log)
    if label.startswith("c-"):
        ids = re.search(r"C engine\s*:\s*([0-9 ]+)", log)
        timing = re.search(r"MEASURE ([0-9.]+) ([0-9.]+)", log)
        if not ids:
            raise RuntimeError(f"No C output from {label}\n{log[-900:]}")
        tokens = list(map(int, ids[1].split()))
        if args.qwen:
            # qwen36 reports total speed including prefill and TTFT directly.
            # Both numbers are rounded by the unmodified upstream executable.
            rate = re.search(r"Speed: ([0-9.]+) tok/s", log)
            ttft = re.search(r"TTFT: ([0-9.]+) s", log)
            if not rate or not ttft:
                raise RuntimeError(f"No qwen36 timings\n{log[-900:]}")
            first = float(ttft[1])
            total = len(tokens) / float(rate[1])
            rest = total - first
        else:
            if not timing:
                raise RuntimeError(f"{label} needs the timer patch in tools/measure.patch")
            first, rest = map(float, timing.groups())
            total = first + rest
        active = "[CUDA] olmoe chain: every layer" in log
        if args.qwen:
            active = bool(re.search(r"\[chain\] qwen36: [1-9][0-9]* layers on CUDA device", log))
        if label == "c-cuda" and not active:
            raise RuntimeError("C CUDA was not active. Check GPU memory.\n" + log[:700])
        if label.startswith("c-vulkan") and not re.search(r"\b[1-9][0-9]* matmuls(?: on the GPU|,|\))", log):
            raise RuntimeError("C Vulkan activity not confirmed. Inspect the log.")
    else:
        if proc.returncode not in (0, 1):
            raise RuntimeError(log[-800:])
        if args.qwen and args.graph == "on" and label != "cpu" and f"Resident GPU graph: {label} " not in log:
            raise RuntimeError(f"Resident {label} graph was not confirmed.\n{log[-500:]}")
        tokens = json.loads(proc.stdout)
        timing = re.search(r"prompt \+ decode (\d+) ms \| first (\d+) ms", log)
        total, first = (float(v) / 1000 for v in timing.groups())
        # Blood derives throughput from nanoseconds. Subtracting printed
        # whole milliseconds introduces substantial error on fast GPUs.
        speed = re.search(r"decode ([0-9.]+) tok/s", log)
        rest = (len(tokens)-1) / float(speed[1]) if speed and float(speed[1]) else total - first
    if len(tokens) != len(reference) or rest <= 0 or first < 0:
        raise RuntimeError(f"invalid benchmark: {log[-500:]}")
    same = sum(a == b for a, b in zip(tokens, reference))
    return dict(engine=label, first_s=first, decode_tps=(len(tokens)-1)/rest,
                generation_s=total, wall_s=elapsed, matches=same, tokens=tokens)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--ref", type=Path, default=C / "ref_olmoe_real.json")
    parser.add_argument("--cpu", type=Path, default=C / "olmoe")
    parser.add_argument("--gpu", type=Path, default=C / "olmoe")
    parser.add_argument("--cache", type=int, default=4)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--qwen", action="store_true", help="use qwen36 with a GGUF and its --ref")
    parser.add_argument("--graph", choices=("auto", "on", "off"), default="auto",
                        help="force or disable Blood's resident graph on Qwen GPUs")
    parser.add_argument("--warm", action="store_true", help="touch all model pages before each run")
    parser.add_argument("--logs", type=Path)
    parser.add_argument("--engines", nargs="+", default=["c-cpu", "cpu"],
                        choices=["c-cpu", "cpu", "c-vulkan", "c-vulkan-dense", "vulkan", "c-cuda", "cuda"])
    args = parser.parse_args()
    for name in ("model", "binary", "ref", "cpu", "gpu"):
        setattr(args, name, getattr(args, name).resolve())
    data = json.loads(args.ref.read_text())
    reference = data["full_ids"][len(data["prompt_ids"]):]
    if len(reference) < 2 or args.repeat < 1:
        parser.error("use at least one run and two generated tokens")
    if args.logs:
        args.logs.mkdir(parents=True, exist_ok=True)
    records = []
    for i in range(args.repeat):
        for label in args.engines[::1 if i % 2 == 0 else -1]:
            path = args.logs / f"{i}-{label}.log" if args.logs else None
            with ExitStack() as stack:
                if args.warm:
                    warm(stack, args.model)
                result = measure(args, label, reference, path)
            records.append(result)
            print(json.dumps(result), flush=True)
    print("Medians: engine   first_s   decode_tok/s   generation_s   wall_s   matches/run")
    for label in args.engines:
        runs = [r for r in records if r["engine"] == label]
        stats = [statistics.median(r[k] for r in runs)
                 for k in ("first_s", "decode_tps", "generation_s", "wall_s")]
        print(label.ljust(16), *(f"{value:9.3f}" for value in stats), [r["matches"] for r in runs])
    if any(r["matches"] != len(reference) for r in records):
        raise SystemExit("Some outputs differ from the reference. Compare the individual results.")


if __name__ == "__main__":
    main()
