"""Optional cross-check against the unmodified upstream converter and C engine.

Run from blood/ after installing ../c/tools/oracle-requirements.txt, building
../c/olmoe and building ./colibri-blood. The CLI itself uses no Python.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import re
import struct
import subprocess
import sys
import tempfile

C = Path(__file__).resolve().parents[2] / "c"


def tensors(folder):
    result = {}
    for shard in folder.glob("*.safetensors"):
        with shard.open("rb") as f:
            size, = struct.unpack("<Q", f.read(8))
            for key, desc in json.loads(f.read(size)).items():
                if key == "__metadata__":
                    continue
                start, end = desc["data_offsets"]
                f.seek(8 + size + start)
                raw = f.read(end - start)
                assert key not in result and len(raw) == end - start
                result[key] = (desc["dtype"], desc["shape"], hashlib.sha256(raw).digest())
    return result


def compare(binary, root):
    hf, converted, native = root / "hf", root / "python", root / "native"
    py = [sys.executable]
    subprocess.run(py + [C / "tools/make_olmoe_tiny.py", "--output", hf], check=True)
    subprocess.run(py + [C / "tools/make_edge_tiny_tokenizer.py", "--vocab-size", "128", hf], check=True)
    subprocess.run(py + [C / "tools/convert_olmoe_merged.py", "--model", hf, "--out", converted], check=True)
    subprocess.run([binary, "convert", hf, native], check=True)
    before, after = tensors(converted), tensors(native)
    assert before and before == after, "tensor mismatch"
    print(f"{len(after)} identical tensors")
    run_env = {**os.environ, "OMP_NUM_THREADS": "2", "COLI_NO_OMP_TUNE": "1",
               "KV16": "0", "IDOT": "0", "SNAP": str(native)}
    ref = hf / "ref_olmoe.json"
    expected = json.loads(ref.read_text())
    for cache in [1, 2, 4, 8]:
        for model in (native, converted):
            got = subprocess.check_output([binary, "verify", model, ref, "--cache", str(cache)])
            assert json.loads(got) == expected["full_ids"][len(expected["prompt_ids"]):]
    assert json.loads(subprocess.check_output([binary, "encode", native, "Hello!"])) == list(b"Hello!")
    rng = random.Random(101)
    tokens = 0
    for length, count in [(1, 12), (5, 25), (16, 16), (40, 40)]:
        prompt = [rng.randrange(128) for _ in range(length)]
        trial = root / "trial.json"
        trial.write_text(json.dumps({"prompt_ids": prompt, "full_ids": prompt + [0] * count}))
        out = subprocess.check_output([C / "olmoe", "8", "8", trial], env=run_env, text=True)
        reference = list(map(int, re.search(r"^C engine\s*:\s*(.*)$", out, re.M)[1].split()))
        assert len(reference) == count
        trial.write_text(json.dumps({"prompt_ids": prompt, "full_ids": prompt + reference}))
        got = subprocess.check_output([binary, "verify", native, trial, "--cache", "2"])
        assert json.loads(got) == reference
        tokens += count
    print(f"{tokens} matching tokens over 4 extra prompts")
    # Failure statuses matter in CI. The upstream C harness prints the score
    # but exits zero on a valid reference with a different continuation.
    expected["full_ids"][-1] = (expected["full_ids"][-1] + 1) % 128
    ref.write_text(json.dumps(expected))
    assert subprocess.run([binary, "verify", native, ref], capture_output=True).returncode == 1
    for args in (["ids", native, "[128]"], ["ids", native, "[]"],
                 ["generate", native, "a", "--cache", "0"], ["convert", hf, native]):
        assert subprocess.run([binary, *args], capture_output=True).returncode == 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", nargs="?", type=Path, default=Path("colibri-blood"))
    with tempfile.TemporaryDirectory() as temp:
        compare(parser.parse_args().binary.resolve(), Path(temp))
