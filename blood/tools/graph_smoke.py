"""Check real-weight Qwen and Llama graphs, rejection, reset and fallback."""
import argparse
import json
import subprocess
from pathlib import Path

from kernel_contexts import REFS, graph_reference


def invoke(binary, model, ids, n, device, *options, fail=False):
    cmd = [binary, "ids", model, json.dumps(ids), "--tokens", str(n),
           "--backend", device, "--stats", *options]
    proc = subprocess.run(cmd, text=True, capture_output=True, check=False, timeout=180)
    if fail:
        assert proc.returncode == 2 and "budget" in proc.stderr, proc.stderr
        return
    assert proc.returncode == 0, proc.stderr
    if "on" in options:
        assert f"Resident GPU graph: {device}" in proc.stderr, proc.stderr
    elif "off" in options or "--gpu-mib" in options:
        assert "Resident GPU graph:" not in proc.stderr
    result = json.loads(proc.stdout)
    assert len(result) == n
    return result


def test(binary, model, ref, devices):
    data = json.loads((REFS / (ref + ".json")).read_text())
    ids = data["prompt_ids"]
    target = data["full_ids"][len(ids):]
    for device in devices:
        expected = graph_reference(REFS / (ref + ".json"), device)["full_ids"][len(ids):]
        graph = ("--graph", "on")
        assert invoke(binary, model, ids, len(expected), device, *graph) == expected
        assert invoke(binary, model, ids, len(target), device, "--graph", "off") == target
        invoke(binary, model, ids, 1, device, *graph, "--gpu-mib", "1", fail=True)
        assert invoke(binary, model, ids, 1, device, "--gpu-mib", "1") == target[:1]
        if ref.startswith("qwen"):
            # A partial prefill must commit only the real rows, including
            # when the next step reuses a recurrent state in the ring.
            for length in (2, 3):
                short = ids[:length]
                single = invoke(binary, model, short, 5, device, *graph, "--batch", "1")
                padded = invoke(binary, model, short, 5, device, *graph, "--batch", "4")
                assert single == padded, (device, length, "partial prefill diverged")
                # A two-token tail at limit 3 cannot fit a padded group.
                tight = invoke(binary, model, short, 1, device, *graph, "--batch", "4",
                               "--ctx-size", str(length+1))
                assert single[:1] == tight, (device, length, "context boundary diverged")
            for name in ("series", "long", "dialog"):
                doc = json.loads((REFS / f"{ref}-{name}.json").read_text())
                prompt = doc["prompt_ids"]
                expected = doc["full_ids"][len(prompt):]
                one = invoke(binary, model, prompt, len(expected), device, *graph, "--batch", "1")
                four = invoke(binary, model, prompt, len(expected), device, *graph, "--batch", "4")
                assert one == four, (device, name, "batch diverged")
                if name == "series":
                    assert four == expected
        print(device, ref, "graph, greedy tokens, batch parity and fallback OK", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("binary", type=Path)
    cli.add_argument("model", type=Path)
    cli.add_argument("reference", help="stem under tools/refs, e.g. qwen3-0.6b-q4_k_m")
    cli.add_argument("--devices", nargs="+", choices=("cuda", "vulkan"), default=["cuda", "vulkan"])
    args = cli.parse_args()
    test(args.binary.resolve(), args.model.resolve(), args.reference, args.devices)
