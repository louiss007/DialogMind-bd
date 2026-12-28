import json
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from dialog_brain.server import DialogService, create_server


class DialogServiceHTTPTests(unittest.TestCase):
    def _start(self, *, service=None, auth_token=None):
        server = create_server(
            "127.0.0.1",
            0,
            service=service or DialogService(auth_level="L1"),
            auth_token=auth_token,
        )
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
        thread.daemon = True
        thread.start()

        def close():
            server.shutdown()
            server.server_close()

        self.addCleanup(close)
        return server, f"http://127.0.0.1:{server.server_address[1]}"

    def _post(self, url, payload, headers=None):
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = Request(
            f"{url}/v1/dialog/turn",
            data=data,
            headers={"Content-Type": "application/json", **(headers or {})},
            method="POST",
        )
        with urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    def test_healthz(self):
        _, base = self._start()
        with urlopen(f"{base}/healthz", timeout=5) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        self.assertEqual(resp.status, 200)
        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["service"], "dialog_brain")
        self.assertEqual(payload["auth_level"], "L1")

    def test_turn_endpoint_and_session_state(self):
        service = DialogService(auth_level="L1")
        _, base = self._start(service=service)
        status, first = self._post(
            base,
            {"session_id": "sess-1", "turn_id": "t1", "text": "查一下尾号一二三四那张卡本期账单"},
        )
        self.assertEqual(status, 200)
        self.assertEqual(first["session_id"], "sess-1")
        self.assertEqual(first["turn_id"], "t1")
        self.assertEqual(first["action"]["action"], "answer")
        self.assertGreaterEqual(len(first["output"]["segments"]), 1)
        self.assertIn("state_version", first)
        self.assertIn("trace", first)
        self.assertEqual(service.session_count, 1)

        status, second = self._post(
            base,
            {"session_id": "sess-1", "text": "哦对了，尾号五六七八那张卡要还多少？"},
        )
        self.assertEqual(status, 200)
        self.assertGreater(second["state_version"], first["state_version"])
        self.assertEqual(service.turns_handled, 2)

        # Separate session starts from its own state version.
        status, other = self._post(
            base,
            {"session_id": "sess-2", "text": "查一下尾号一二三四那张卡本期账单"},
        )
        self.assertEqual(status, 200)
        self.assertEqual(other["session_id"], "sess-2")
        self.assertEqual(other["state_version"], first["state_version"])

    def test_auth_and_invalid_requests(self):
        _, base = self._start(auth_token="secret")
        with urlopen(f"{base}/healthz", timeout=5) as resp:
            self.assertEqual(resp.status, 200)

        data = json.dumps({"text": "你好"}).encode("utf-8")
        req = Request(
            f"{base}/v1/dialog/turn",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self.assertRaises(HTTPError) as ctx:
            urlopen(req, timeout=5)
        self.assertEqual(ctx.exception.code, 401)

        status, payload = self._post(
            base,
            {"text": "查一下尾号一二三四那张卡本期账单"},
            headers={"Authorization": "Bearer secret"},
        )
        self.assertEqual(status, 200)
        self.assertEqual(payload["session_id"], "default")

        bad = Request(
            f"{base}/v1/dialog/turn",
            data=b'{"text": "   "}',
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer secret",
            },
            method="POST",
        )
        with self.assertRaises(HTTPError) as ctx:
            urlopen(bad, timeout=5)
        self.assertEqual(ctx.exception.code, 400)

        invalid_json = Request(
            f"{base}/v1/dialog/turn",
            data=b"{not-json",
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer secret",
            },
            method="POST",
        )
        with self.assertRaises(HTTPError) as ctx:
            urlopen(invalid_json, timeout=5)
        self.assertEqual(ctx.exception.code, 400)

        with self.assertRaises(HTTPError) as ctx:
            urlopen(f"{base}/unknown", timeout=5)
        self.assertEqual(ctx.exception.code, 404)

    def test_invalid_config_validation(self):
        with self.assertRaises(ValueError):
            DialogService(auth_level="L9")
        with self.assertRaises(ValueError):
            DialogService(max_sessions=0)


if __name__ == "__main__":
    unittest.main()
