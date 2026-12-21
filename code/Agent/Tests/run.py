import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import subprocess
import tempfile
import threading


class Mock(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert self.path == "/v1/chat/completions" and body["model"] == "po3-1.0a"
        last = body["messages"][-1]["content"]
        if last == "test":
            value = json.dumps(dict(tool="create", path="sample.txt", text="hello"))
        elif "sample.txt" in last:
            value = json.dumps(dict(tool="ask", text="continue?"))
        else:
            assert last.endswith("OK")
            value = "done"
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps({"choices": [{"message": {"content": value}}]}).encode())


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp, HTTPServer(("127.0.0.1", 0), Mock) as server:
        binary = str(Path(temp) / "check")
        subprocess.run(["swiftc", "-swift-version", "6", "Core.swift", "Session.swift",
                        "Tests/Check.swift", "-o", binary], check=True, cwd=Path(__file__).resolve().parents[1])
        threading.Thread(target=server.serve_forever, daemon=True).start()
        subprocess.run([binary, str(server.server_port)], timeout=20, check=True)
