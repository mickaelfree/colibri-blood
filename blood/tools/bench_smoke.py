"""Check the standalone Blood benchmark against the supplied model's GGUF reference."""
import argparse
import json
from pathlib import Path
import subprocess


def check(args):
    binary = args.binary.resolve()
    model = args.model.resolve()
    reference = json.loads(args.reference.read_text())
    ids = reference["prompt_ids"]
    target = reference["full_ids"][len(ids):]
    cmd = [binary, "-m", model, "--bench", "--prompt-ids", json.dumps(ids), "-n", str(len(target))]
    for backend in args.devices:
        opts = ["--backend", backend, "--graph", "off" if backend == "cpu" else "on"]
        runs = subprocess.check_output(cmd + opts + ["-r", "2"], text=True).splitlines()
        assert len(runs) == 2
        for i, line in enumerate(runs, 1):
            trial = json.loads(line)
            t = trial["timings"]
            assert trial["round"] == i and trial["backend"] == backend
            assert trial["graph"] == (backend != "cpu") and trial["tokens"] == target
            assert t["prompt_n"] == len(ids) and t["cache_n"] == 0 and t["prompt_ms"] > 0
            assert t["predicted_n"] == len(target) and t["predicted_ms"] > 0
            assert abs(t["predicted_per_second"] * t["predicted_ms"] - 1000 * (len(target)-1)) < .001
        print(backend, args.reference.stem, "two warm runs matched", flush=True)
    for flags in (["-r", "0"], ["-r", "101"], ["--temp", "0.5"], ["-n", "1"]):
        res = subprocess.run(cmd + flags, capture_output=True)
        assert res.returncode == 2 and not res.stdout, res


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("binary", type=Path)
    cli.add_argument("model", type=Path)
    cli.add_argument("reference", type=Path)
    cli.add_argument("--devices", nargs="+", choices=("cpu", "cuda", "vulkan"), default=["cuda", "vulkan"])
    check(cli.parse_args())
