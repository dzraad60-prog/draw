#!/usr/bin/env python3
"""Local Cloudflare Workers AI bridge. No Worker needed. Run: python cloudeflare.py"""
import http.server, json, os, urllib.request, urllib.error
MODEL = "@cf/black-forest-labs/flux-2-klein-4b"
API = "https://api.cloudflare.com/client/v4/accounts"
PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vr-sketch-studio.html")

class H(http.server.BaseHTTPRequestHandler):
    def reply(self, code, body, kind="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "X-CF-Token, X-CF-Account")
        self.send_header("Access-Control-Allow-Private-Network", "true")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.reply(204, b"")

    def do_GET(self):
        if not os.path.exists(PAGE):
            return self.reply(404, b"Put vr-sketch-studio.html next to this script", "text/plain")
        with open(PAGE, "rb") as f:
            self.reply(200, f.read(), "text/html; charset=utf-8")

    def do_POST(self):
        token = self.headers.get("X-CF-Token", "").strip()
        acc = self.headers.get("X-CF-Account", "").strip()
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        auth = {"Authorization": "Bearer " + token}
        try:
            if not acc:  # works if the token is allowed to list its account
                with urllib.request.urlopen(urllib.request.Request(API, headers=auth), timeout=20) as r:
                    found = json.load(r).get("result") or []
                if not found:
                    return self.reply(400, b'{"error":"Add your Account ID in the app"}')
                acc = found[0]["id"]
            auth["Content-Type"] = self.headers.get("Content-Type", "")
            req = urllib.request.Request(f"{API}/{acc}/ai/run/{MODEL}", data=body, headers=auth)
            with urllib.request.urlopen(req, timeout=90) as r:
                self.reply(200, r.read())
        except urllib.error.HTTPError as e:
            self.reply(e.code, e.read())
        except Exception as e:
            self.reply(502, json.dumps({"error": str(e)}).encode())

print("Open http://localhost:8000")
http.server.ThreadingHTTPServer(("127.0.0.1", 8000), H).serve_forever()
