"""Local API tests against a supplied Colibri Blood executable and model."""
import argparse
import http.client
import json
import socket
import subprocess
import time
from pathlib import Path


def check(binary, model, backend, llama=False):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = [binary, "-m", model, "--server"] if llama else [binary, "serve", model]
    command += ["--port", str(port), "--backend", backend, "--stats"]
    with subprocess.Popen(command) as proc:
        def call(route, data=None, code=200, **headers):
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=180)
            body = json.dumps(data) if data is not None else None
            try:
                conn.request("GET" if body is None else "POST", route, body,
                             {"Content-Type": "application/json", **headers})
                resp = conn.getresponse()
                result = json.loads(resp.read())
                assert resp.status == code, (result, resp.status)
                return result
            finally:
                conn.close()

        try:
            for _ in range(1200):
                if proc.poll() is not None:
                    raise RuntimeError("server exited")
                try:
                    assert call("/health") == {"status": "ok"}
                    break
                except ConnectionRefusedError:
                    time.sleep(.1)
            assert call("/v1/models")["data"][0]["id"] == "colibri-blood"
            if model.suffix == ".gguf":
                prompt = "Once upon a time"
                ids = call("/tokenize", {"content": prompt, "add_special": True})["tokens"]
                assert call("/detokenize", {"tokens": ids}) == {"content": prompt}
                assert "error" in call("/detokenize", {"tokens": [99999999]}, 400)
                assert "error" in call("/completion", {"prompt": prompt, "top_p": 0}, 400)
                sample = {"prompt": prompt, "temperature": .8, "top_k": 12, "top_p": .9,
                          "seed": 12345, "n_predict": 8}
                first = call("/completion", sample)
                assert first["tokens_predicted"] <= 8 and first["content"]
                call("/completion", {"prompt": "1, 2, 3, 4, 5, 6,", "n_predict": 32})
                again = call("/completion", sample)
                assert first["content"] == again["content"]
                req = dict(sample, prompt=ids, return_tokens=True, ignore_eos=True)
                result = call("/completion", req)
                assert len(result["tokens"]) == result["tokens_predicted"] == 8
                assert result["content"].startswith(first["content"])
                timing = result["timings"]
                assert timing["cache_n"] == 0 and timing["prompt_n"] == len(ids)
                assert timing["predicted_n"] == 8 and timing["predicted_ms"] > 0
                assert "error" in call("/completion", dict(req, prompt=[99999999]), 400)
            chat = "/v1/chat/completions"
            assert "error" in call(chat, {}, 400)
            assert "error" in call(chat, {"stream": True}, 400)
            assert "error" in call("/health", None, 400, Origin="http://example.org")
            assert "error" in call("/health", None, 400, Host="example.org")
            data = {"messages": [{"role": "user", "content": "Quelle est la capitale de la France ?"}],
                    "temperature": 0, "max_tokens": 9,
                    "chat_template_kwargs": {"enable_thinking": False}}
            first = call(chat, data)["choices"][0]["message"]
            assert first["role"] == "assistant" and first["content"]
            thinking = call(chat, dict(data, chat_template_kwargs={"enable_thinking": True}))
            message = thinking["choices"][0]["message"]
            assert message["role"] == "assistant" and (message["content"] or message.get("reasoning_content"))
            other = call("/v1/completions", {"prompt": "Bonjour", "max_tokens": 2})
            assert other["usage"]["completion_tokens"] <= 2
            assert call(chat, data)["choices"][0]["message"] == first
            print("Local HTTP checks passed", first)
        finally:
            proc.terminate()
            proc.wait(timeout=15)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("binary", type=Path)
    cli.add_argument("model", type=Path)
    cli.add_argument("--backend", default="cpu")
    cli.add_argument("--llama", action="store_true")
    args = cli.parse_args()
    check(args.binary.resolve(), args.model, args.backend, args.llama)
