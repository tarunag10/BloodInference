"""Real HTTP/1.1 test using only a transient, local child and synthetic requests."""
import http.client
import json
import socket
import subprocess
import sys
import time
from pathlib import Path


def check(binary, model, real):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    process = subprocess.Popen([binary, "serve", "--model", model, "--port", str(port),
                                "--prefix-cache"])
    try:
        for _ in range(600):
            if process.poll() is not None:
                raise RuntimeError("server exited")
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=.1):
                    break
            except OSError:
                time.sleep(.05)
        else:
            raise TimeoutError("startup")
        body = dict(messages=[dict(role="user", content="Name three fruits.")],
                    max_tokens=5, temperature=0, repetition_penalty=1)

        def stream():
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=180)
            start = time.monotonic()
            conn.request("POST", "/api/chat", json.dumps(body), {"Content-Type":"application/json"})
            res = conn.getresponse()
            assert res.status == 200 and res.chunked and not res.getheader("Content-Length")
            assert res.getheader("Content-Type").startswith("text/event-stream")
            events, times = [], []
            for line in res:
                if line.startswith(b"data: "):
                    times.append(round((time.monotonic()-start)*1000, 3))
                    events.append(json.loads(line[6:]))
            conn.close()
            done = events.pop()
            assert done["done"] and len(events) == done["tokens"] and len(events) >= 2
            assert "".join(e["token"] for e in events) == done["text"]
            if real:
                assert times[-2] - times[0] > 10, times
                assert [e["id"] for e in events] == [19641, 25322, 525, 40676, 11]
            return dict(ms=times, final=done)

        cold, warm = stream(), stream()
        assert cold["final"]["reused"] == 0
        assert warm["final"]["reused"] == warm["final"]["prompt_tokens"]-1
        assert cold["final"]["text"] == warm["final"]["text"]
        print(json.dumps(dict(cold=cold, warm=warm), indent=2))
    finally:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


if __name__ == "__main__":
    check(str(Path(sys.argv[1]).resolve()), sys.argv[2], "--qwen" in sys.argv)
