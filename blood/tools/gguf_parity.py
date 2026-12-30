"""Generate two-shard MoE models, compare greedy decoding to a NumPy oracle.

The oracle evaluates the entire growing prefix, without a cache, in float64.
No pretrained weights, tokenizer, network access or GPU required.
"""
import argparse
import json
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np


def string(value):
    raw = value.encode()
    return struct.pack("<Q", len(raw)) + raw


def shard(file, meta, tensors):
    header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(meta)))
    for key, value in meta.items():
        header += string(key)
        if isinstance(value, str):
            header += struct.pack("<I", 8) + string(value)
        elif key in ("split.count", "split.no"):
            header += struct.pack("<IH", 2, value)
        else:
            header += struct.pack("<II", 4, value)
    data = bytearray()
    for name, value in tensors:
        header += string(name) + struct.pack("<I", value.ndim)
        header += struct.pack("<" + "Q" * value.ndim, *reversed(value.shape))
        header += struct.pack("<IQ", 0, len(data))
        data += value.astype("<f4").tobytes()
        data += bytes(-len(data) % 32)
    file.write_bytes(header + bytes(-len(header) % 32) + data)


def make(folder, arch):
    rng = np.random.default_rng(216)
    fields = {"embedding_length": 16, "block_count": 1, "attention.head_count": 2,
              "attention.head_count_kv": 2, "expert_count": 4, "expert_used_count": 2,
              "feed_forward_length": 12}
    shape = {"attn_norm": (16,), "attn_q": (16, 16), "attn_k": (16, 16),
             "attn_v": (16, 16), "attn_output": (16, 16), "ffn_gate_inp": (4, 16),
             "ffn_gate_exps": (4, 12, 16), "ffn_up_exps": (4, 12, 16),
             "ffn_down_exps": (4, 16, 12), "ffn_norm": (16,)}
    if arch != "llama":
        shape["attn_q_norm"] = shape["attn_k_norm"] = (16 if arch == "olmoe" else 8,)
    if arch == "qwen35moe":
        fields.update({"rope.dimension_count": 4, "expert_shared_feed_forward_length": 12})
        shape["post_attention_norm"] = shape.pop("ffn_norm")
        shape.update(attn_q=(32, 16), ffn_gate_shexp=(12, 16), ffn_up_shexp=(12, 16),
                     ffn_down_shexp=(16, 12), ffn_gate_inp_shexp=(16,))
    layout = {"blk.0." + k: v for k, v in shape.items()}
    layout.update(token_embd=(48, 16), output_norm=(16,), output=(48, 16))
    weights = {k: (rng.normal(size=s) * .23 + int("norm" in k)).astype("f").astype("d")
               for k, s in layout.items()}
    tensors = [(k + ".weight", v) for k, v in weights.items()]
    meta = {"general.architecture": arch, **{arch + "." + k: v for k, v in fields.items()}}
    for index in range(2):
        part = dict(meta if not index else {})
        part.update({"split.count": 2, "split.no": index, "split.tensors.count": len(tensors)})
        shard(folder / f"{arch}-{index+1:05d}-of-00002.gguf", part, tensors[index::2])
    return folder / f"{arch}-00001-of-00002.gguf", weights


def oracle(weights, ids, arch):
    def norm(x, scale):
        return x * scale / np.sqrt((x * x).mean(axis=-1, keepdims=True) + 1e-5)

    def softmax(x):
        ex = np.exp(x - x.max(axis=-1, keepdims=True))
        return ex / ex.sum(axis=-1, keepdims=True)

    def sigmoid(x):
        return 1 / (1 + np.exp(-x))

    def rotate(x):
        half = 2 if hybrid else 4
        phase = np.arange(len(ids))[:, None, None] * 10000.0 ** (-np.arange(half) / half)
        a = x[..., :half*2]
        lo, hi = (a[..., ::2], a[..., 1::2]) if arch == "llama" else np.split(a, 2, axis=-1)
        z = (lo + 1j * hi) * np.exp(1j * phase)
        rot = (np.stack([z.real, z.imag], axis=-1).reshape(a.shape) if arch == "llama"
               else np.concatenate([z.real, z.imag], axis=-1))
        return np.concatenate([rot, x[..., half * 2:]], axis=-1)

    hybrid = arch == "qwen35moe"
    w = {k[6:]: v for k, v in weights.items() if k.startswith("blk.0.")}
    x = weights["token_embd"][ids]
    a = norm(x, w["attn_norm"])
    q, k, v = [a @ w["attn_" + key].T for key in "qkv"]
    if hybrid:
        q, gate = np.split(q.reshape(-1, 2, 16), 2, axis=-1)
    if arch == "olmoe":
        q, k = norm(q, w["attn_q_norm"]), norm(k, w["attn_k_norm"])
    q, k, v = [y.reshape(-1, 2, 8) for y in (q, k, v)]
    if arch.startswith("qwen"):
        q, k = norm(q, w["attn_q_norm"]), norm(k, w["attn_k_norm"])
    scores = np.einsum("lhd,mhd->hlm", rotate(q), rotate(k)) / np.sqrt(8)
    scores[:, np.triu_indices(len(x), 1)[0], np.triu_indices(len(x), 1)[1]] = -np.inf
    result = np.einsum("hlm,mhd->lhd", softmax(scores), v)
    if hybrid:
        result *= sigmoid(gate)
    x = x[-1] + w["attn_output"] @ result[-1].reshape(-1)
    y = norm(x, w["post_attention_norm" if hybrid else "ffn_norm"])
    route = softmax(w["ffn_gate_inp"] @ y)
    top = route.argsort()[-2:]
    if arch != "olmoe":
        route /= route[top].sum()
    for expert in top:
        z = w["ffn_gate_exps"][expert] @ y
        up = w["ffn_up_exps"][expert] @ y
        x += route[expert] * (w["ffn_down_exps"][expert] @ (z * sigmoid(z) * up))
    if hybrid:
        z = w["ffn_gate_shexp"] @ y
        up = w["ffn_up_shexp"] @ y
        x += sigmoid(y @ w["ffn_gate_inp_shexp"]) * (w["ffn_down_shexp"] @ (z * sigmoid(z) * up))
    return int(np.argmax(weights["output"] @ norm(x, weights["output_norm"])))


def test(binary, folder, devices):
    for arch in ("olmoe", "llama", "qwen3moe", "qwen35moe"):
        model, w = make(folder, arch)
        ids = [12, 7, 29, 1, 5]
        for _ in range(16):
            ids.append(oracle(w, ids, arch))
        for device in devices:
            output = subprocess.check_output([binary, "ids", model, json.dumps(ids[:5]),
                                              "--tokens", "16", "--backend", device])
            assert json.loads(output) == ids[5:], (arch, device, output, ids)
            print(f"{arch} {device} 16/16")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("binary", type=Path)
    cli.add_argument("--devices", nargs="+", default=["cpu"])
    args = cli.parse_args()
    with tempfile.TemporaryDirectory() as root:
        test(args.binary.resolve(), Path(root), args.devices)
