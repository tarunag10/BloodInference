"""Socket-level checks of invalid input, slot contention, abort and default cache policy."""
import http.client
import json
import socket
import struct
import subprocess
import sys
import time

with socket.socket() as probe:
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]

proc = subprocess.Popen([sys.argv[1], "serve", "--model", sys.argv[2], "--port", str(port)])


def request(body):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request("POST", "/api/chat", json.dumps(body), {"Content-Type":"application/json"})
    return c, c.getresponse()


try:
    for _ in range(200):
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=.1):
                break
        except OSError:
            if proc.poll() is not None:
                raise RuntimeError("child exited")
            time.sleep(.05)
    msg = {"role": "user", "content": "Name three fruits."}
    for messages in ([], [msg]*65):
        c, res = request({"messages": messages})
        assert res.status == 400
        res.read()
        c.close()
    body = {"messages":[msg], "max_tokens":512, "temperature":0}
    c, res = request(body)
    assert res.status == 200 and res.chunked
    assert res.readline().startswith(b"data: ")
    busy, other = request(body)
    assert other.status == 503, other.status
    other.read()
    busy.close()
    # Force a TCP reset in the middle of generation.
    res.fp.raw._sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    res.close()
    c.close()
    body["max_tokens"] = 3
    for _ in range(2):
        for attempt in range(60):
            c, res = request(body)
            if res.status != 503:
                break
            res.read()
            c.close()
            time.sleep(.02)
        assert res.status == 200, res.status
        events = [json.loads(line[6:]) for line in res if line.startswith(b"data: ")]
        done = events[-1]
        assert done["done"] and done["reused"] == 0 and done["decode_steps"] == 2, done
        c.close()
    print("PASS: 400 empty and >64, 503 overlap, reset recovery, prefix cache off by default")
finally:
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
