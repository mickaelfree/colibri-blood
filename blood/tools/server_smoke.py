"""Local API tests against a supplied Colibri Blood executable and model."""
from pathlib import Path
import argparse
import http.client
import json
import socket
import subprocess
import time


def check(binary, model, backend):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = [binary, "serve", model, "--port", str(port), "--backend", backend, "--stats"]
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
            chat = "/v1/chat/completions"
            assert "error" in call(chat, {}, 400)
            assert "error" in call(chat, {"stream": True}, 400)
            assert "error" in call("/health", None, 400, Origin="http://example.org")
            assert "error" in call("/health", None, 400, Host="example.org")
            data = {"messages": [{"role": "user", "content": "Quelle est la capitale de la France ?"}],
                    "temperature": 0, "max_tokens": 9}
            first = call(chat, data)["choices"][0]["message"]
            assert first["role"] == "assistant" and first["content"]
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
    args = cli.parse_args()
    check(args.binary.resolve(), args.model, args.backend)
