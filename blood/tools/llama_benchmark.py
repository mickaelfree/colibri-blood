"""Compare two local, warm, single-user inference servers on identical GGUFs."""
import argparse
import contextlib
import csv
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import socket
from statistics import median
import subprocess
import time

REFS = Path(__file__).parent / "refs"
MODELS = {"q3": "qwen3-0.6b-q4_k_m", "q35": "qwen3.5-0.8b-q4_k_m",
          "q25": "qwen2.5-1.5b-instruct-q4_k_m"}
DEVICES = {"cuda": "CUDA0", "vulkan": "Vulkan0"}
ENGINES = ("llama.cpp", "llama-blood")
FIELDS = ("model", "backend", "prompt", "batch", "round", "order", "engine",
          "cache_n", "prompt_n", "predicted_n", "prompt_ms", "predicted_ms",
          "decode_tps", "wall_ms", "common_prefix", "ids_sha256")


def request(port, body=None, timeout=600):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        if body is None:
            conn.request("GET", "/health")
        else:
            conn.request("POST", "/completion", json.dumps(body), {"Content-Type": "application/json"})
        response = conn.getresponse()
        data = response.read()
        if response.status != 200:
            raise RuntimeError(f"{response.status} {data[:256]}")
        return json.loads(data)
    finally:
        conn.close()


@contextlib.contextmanager
def serve(args, model, backend, engine, log):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = os.environ.copy()
    dev = DEVICES[backend]
    if engine == "llama.cpp":
        binary = getattr(args, backend).resolve()
        env["LD_LIBRARY_PATH"] = str(binary.parent) + ":" + env.get("LD_LIBRARY_PATH", "")
        cmd = [binary, "--host", "127.0.0.1", "--no-webui", "-np", "1", "-t", "8",
               "-ngl", "all", "--device", dev, "--no-cache-prompt", "--verbosity", "4"]
    else:
        cmd = [args.blood.resolve(), "--server", "--backend", backend, "--stats",
               "--graph", "on", "--batch", str(args.batch)]
    cmd += ["--port", str(port), "-c", "4096", "-m", model.resolve()]
    with log.open("w") as out:
        proc = subprocess.Popen(cmd, stdout=out, stderr=out, env=env)
        try:
            deadline = time.monotonic() + 600
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"{engine} exited. Check {log}")
                try:
                    if request(port, timeout=1).get("status") == "ok":
                        break
                except (OSError, RuntimeError, http.client.HTTPException):
                    pass
                time.sleep(.15)
            else:
                raise TimeoutError(log)
            text = log.read_text(errors="replace")
            if engine == "llama.cpp":
                layers = re.search(r"offloaded (\d+)/(\d+) layers to GPU", text)
                if (f"using device {dev}" not in text or not layers or
                        layers[1] != layers[2] or int(layers[1]) < 1):
                    raise RuntimeError(f"GPU offload unverified. Check {log}")
            elif f"Resident GPU graph: {backend}" not in text:
                raise RuntimeError(f"Missing GPU graph. Check {log}")
            yield port
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def measure(port, ids, n):
    body = dict(prompt=ids, n_predict=n, temperature=0, top_k=1, cache_prompt=False,
                ignore_eos=True, return_tokens=True, stream=False)
    start = time.perf_counter_ns()
    res = request(port, body)
    wall = (time.perf_counter_ns() - start) / 1e6
    t = res["timings"]
    tokens = res["tokens"]
    if (t["cache_n"], t["prompt_n"], t["predicted_n"], len(tokens)) != (0, len(ids), n, n):
        raise RuntimeError(f"cache/length mismatch {t}")
    stats = {k: t[k] for k in FIELDS[7:12]}
    stats["decode_tps"] = round((n - 1) * 1000 / t["predicted_ms"], 3)
    stats["wall_ms"] = round(wall, 4)
    stats["ids_sha256"] = hashlib.sha256(json.dumps(tokens).encode()).hexdigest()
    return tokens, stats


def benchmark(args, model, backend, output):
    name = MODELS[model]
    tag = f"{name}-{backend}"
    with contextlib.ExitStack() as stack:
        ports = {e: stack.enter_context(serve(args, getattr(args, model), backend, e,
                                              args.logs / f"{tag}-{e}.log")) for e in ENGINES}
        for prompt in args.prompts:
            ids = json.loads((REFS / f"{name}-{prompt}.json").read_text())["prompt_ids"]
            speeds = {e: [] for e in ENGINES}
            prefix = []
            for i in range(args.rounds + 1):
                order = ENGINES if i % 2 else ENGINES[::-1]
                pair = {e: measure(ports[e], ids, args.tokens) for e in order}
                sequences = [pair[e][0] for e in ENGINES]
                (args.logs / f"{tag}-{prompt}-{i}.json").write_text(json.dumps(sequences))
                if i == 0:  # Warm each distinct prompt shape on each server.
                    continue
                common = next((j for j, (a, b) in enumerate(zip(*sequences)) if a != b), args.tokens)
                prefix.append(common)
                for j, e in enumerate(order):
                    stats = pair[e][1]
                    speeds[e].append(stats["decode_tps"])
                    output.writerow(dict(model=name, backend=backend, prompt=prompt, round=i,
                                         engine=e, order=j + 1, common_prefix=common,
                                         batch=args.batch if e == "llama-blood" else "", **stats))
            a, b = [median(speeds[e]) for e in ENGINES]
            print(tag, prompt, f"cpp {a:.1f}, blood {b:.1f}, {b/a-1:+.1%}, prefix {min(prefix)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["blood", *DEVICES, *MODELS, "output", "logs"]:
        parser.add_argument("--" + key, type=Path, required=key in ("blood", "output", "logs"))
    parser.add_argument("--rounds", default=6, type=int)
    parser.add_argument("--tokens", default=128, type=int)
    parser.add_argument("--batch", default=4, type=int, choices=[1, 4])
    parser.add_argument("--prompts", nargs="+", choices=["dialog", "series", "long"],
                        default=["dialog", "series", "long"])
    args = parser.parse_args()
    if not any(getattr(args, b) for b in DEVICES) or not any(getattr(args, m) for m in MODELS):
        parser.error("supply at least one llama-server (--cuda or --vulkan) and model (--q3, --q35 or --q25)")
    if args.rounds < 1 or args.tokens < 2:
        parser.error("need at least one round and two output tokens")
    args.logs.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        for backend in DEVICES:
            for model in MODELS:
                if getattr(args, backend) and getattr(args, model):
                    benchmark(args, model, backend, writer)
                    out.flush()


if __name__ == "__main__":
    main()
