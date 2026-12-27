"""Check stored snapshot identity and the real server's read-only API."""
from __future__ import annotations

from http.client import HTTPConnection
import json
from pathlib import Path
import os
import socket
import subprocess
import sys
import time
from tempfile import TemporaryDirectory
from unittest import TestCase

from autotango import REPO_ROOT
from autotango.training.contracts import digest


class HTTPTests(TestCase):
    def test_live_server(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        with TemporaryDirectory() as tmp:
            env = dict(os.environ, TRIBODY_OFFLINE="1", TRIBODY_ASCEND_HOME=tmp)
            proc = subprocess.Popen([sys.executable, "-B", "-m", "autotango", "studio",
                                     "--host", "127.0.0.1", "--port", str(port)],
                                    cwd=REPO_ROOT, env=env, stdout=subprocess.DEVNULL)
            try:
                conn = HTTPConnection("127.0.0.1", port, timeout=30)
                for _ in range(100):
                    try:
                        conn.connect()
                        break
                    except ConnectionRefusedError:
                        self.assertIsNone(proc.poll())
                        time.sleep(.1)
                self.addCleanup(conn.close)

                def get(path, status=200, method="GET"):
                    conn.request(method, path)
                    resp = conn.getresponse()
                    data = resp.read()
                    self.assertEqual(resp.status, status, path)
                    self.assertTrue(data)
                    return json.loads(data) if path.startswith("/api/") else data

                api = "/api/autotango/v4/training"
                self.assertIn(b'/v4', get("/"))
                self.assertIn(b'v3', get("/v3"))
                self.assertIn(b"app.js", get("/v4"))
                self.assertEqual(get("/api/autotango/v3")["version"], "3.0.0")
                snap = get(api)
                self.assertEqual(snap["schema"], "autotango.studio.training.v1")
                if snap["state"] == "ready":
                    self.assertEqual(snap["result"]["fsir_id"], digest(snap["fsir"]))
                    self.assertTrue(snap["frontier"])
                    self.assertLessEqual(len(snap["timeline"]), 100)
                    row = get(api + "/timeline?limit=1&snapshot_id=" + snap["snapshot_id"])
                    self.assertEqual(len(row["items"]), 1)
                get(api + "?limit=1&limit=2", 400)
                get(api + "/%2e%2e", 400)
                get(api + "/unknown", 404)
                get(api, 405, "POST")
            finally:
                proc.terminate()
                proc.wait(timeout=10)
