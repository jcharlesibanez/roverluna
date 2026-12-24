"""Optional loopback-only physics runner. Serve only this planner and reports made here."""

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import re
import secrets
from types import SimpleNamespace

from .planning import SCHEMA


def make_server(path, policy, root=Path("runs")):
    token = secrets.token_urlsafe(24)
    page = Path(path).read_text().replace("<head>", f'<head><meta name="runner" content="{token}">', 1).encode()
    jobs = {}

    class Handler(BaseHTTPRequestHandler):
        def reply(self, code, content, mime="application/json"):
            body = content if isinstance(content, bytes) else json.dumps(content).encode()
            self.send_response(code)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            self.wfile.write(body)

        def valid_host(self):
            return self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}"

        def do_GET(self):
            if not self.valid_host():
                return self.reply(403, "Unknown host")
            if self.path == "/":
                return self.reply(200, page, "text/html")
            match = re.fullmatch(r"/([0-9a-f]+)/((?:index|trial-[0-9]+-[0-9]+)\.html|results\.json)", self.path)
            if not match or match[1] not in jobs:
                return self.reply(404, "Report not found")
            file = jobs[match[1]] / match[2]
            if not file.is_file() or file.is_symlink():
                return self.reply(404, "Report not found")
            self.reply(200, file.read_bytes(), "text/html" if file.suffix == ".html" else "application/json")

        def do_POST(self):
            if self.path != "/study" or not self.valid_host() or self.headers.get("X-Runner") != token:
                return self.reply(403, "Invalid planner session")
            try:
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length < 65536:
                    return self.reply(413, "Expected a small deployment without preview tracks")
                plan = json.loads(self.rfile.read(length))
                if not isinstance(plan, dict) or plan.get("schema") != SCHEMA:
                    return self.reply(400, "Expected a planner deployment")
                from .study import execute

                job = secrets.token_hex(8)
                folder = Path(root) / ("planner-" + job)
                folder.mkdir(parents=True)
                source = folder / "plan.json"
                source.write_text(json.dumps(plan))
                out = folder / "study"
                execute(SimpleNamespace(file=source, policy=policy, out=out, trial=None, design=None, sensors=False))
                jobs[job] = out
                self.reply(200, dict(report=f"/{job}/index.html", results=f"/{job}/results.json"))
            except (ValueError, OSError, RuntimeError) as e:
                self.reply(400, str(e))

    return HTTPServer(("127.0.0.1", 0), Handler)


def serve(path, policy):
    with make_server(path, policy) as server:
        print(f"Open http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
