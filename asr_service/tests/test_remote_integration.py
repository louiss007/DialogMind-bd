import socket
import sys
import threading
import time
import unittest
from pathlib import Path

import numpy as np
import uvicorn

_HERE = Path(__file__).resolve()
_ROOT = _HERE.parents[2]
_SRC = _HERE.parents[1] / "src"
for _p in (str(_SRC), str(_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from asr_service import (  # noqa: E402
    RemoteASRError,
    RemoteASRStream,
    ServiceConfig,
    VADConfig,
)
from asr_service.audio import float32_to_pcm16_bytes  # noqa: E402
from asr_service.server import create_app  # noqa: E402


def tone_pcm(duration_s=0.5, sample_rate=8000, freq=440.0, amp=0.3) -> bytes:
    t = np.arange(int(sample_rate * duration_s), dtype=np.float32) / sample_rate
    return float32_to_pcm16_bytes(amp * np.sin(2 * np.pi * freq * t))


def silence_pcm(duration_s=0.5, sample_rate=8000) -> bytes:
    return float32_to_pcm16_bytes(np.zeros(int(sample_rate * duration_s), dtype=np.float32))


def free_port() -> int:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


class UvicornServerThread:
    def __init__(self, app):
        self.port = free_port()
        config = uvicorn.Config(
            app, host="127.0.0.1", port=self.port, log_level="error", ws="websockets"
        )
        self.server = uvicorn.Server(config)
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def __enter__(self):
        self.thread.start()
        deadline = time.time() + 10
        while time.time() < deadline:
            if self.server.started:
                try:
                    with socket.create_connection(("127.0.0.1", self.port), timeout=0.2):
                        return self
                except OSError:
                    pass
            time.sleep(0.05)
        raise RuntimeError("uvicorn server did not start in time")

    def __exit__(self, exc_type, exc, tb):
        self.server.should_exit = True
        self.thread.join(timeout=5)

    @property
    def ws_url(self) -> str:
        return f"ws://127.0.0.1:{self.port}/v1/asr/stream"


class RemoteIntegrationTests(unittest.TestCase):
    def _config(self, auth_token=None):
        return ServiceConfig(
            sample_rate=8000,
            backend="scripted",
            scripted_utterances=[
                {"text": "查一下尾号一二三四那张卡本期账单", "confidence": 0.93},
                {"text": "哦对了，尾号五六七八那张卡要还多少？", "confidence": 0.88},
            ],
            vad=VADConfig(
                frame_ms=20,
                energy_threshold_db=-40,
                min_speech_ms=100,
                min_silence_ms=300,
            ),
            auth_token=auth_token,
            provider_name="remote_test",
        )

    def test_websocket_server_to_dialog_brain_two_turns(self):
        from dialog_brain import (
            DecisionLayer,
            GenerationLayer,
            MockTools,
            Orchestrator,
            UnderstandingLayer,
        )

        cfg = self._config()
        orch = Orchestrator(
            tools=MockTools(),
            nlu=UnderstandingLayer(asr_confidence=0.91),
            decision=DecisionLayer(),
            generation=GenerationLayer(),
            auth_level="L1",
        )
        audio = (
            tone_pcm(0.4)
            + silence_pcm(0.4)
            + tone_pcm(0.4, freq=550.0)
            + silence_pcm(0.4)
        )
        chunks = [audio[i : i + 1600] for i in range(0, len(audio), 1600)]

        with UvicornServerThread(create_app(cfg)) as server:
            stream = RemoteASRStream(
                server.ws_url,
                sample_rate=cfg.sample_rate,
                hotwords=cfg.hotwords,
            )
            turns = orch.consume_asr_stream(stream, chunks)

        self.assertEqual(len(turns), 2)
        r1, r2 = turns
        self.assertEqual(r1.action.action, "answer")
        self.assertEqual(r2.state.task("t1").status, "suspended")
        self.assertEqual(r2.state.task("t2").status, "active")
        self.assertEqual(r2.frame.subject.id, "CARD_5678")
        self.assertEqual(r2.frame.asr["confidence"], 0.88)
        self.assertEqual(
            [s.text for s in r2.output.segments],
            [
                "尾号五六七八这张卡，",
                "本期应还一千一百五十元整，",
                "最后还款日是十二月二十五号。",
            ],
        )
        self.assertEqual(
            r2.output.fact_bindings,
            {
                "一千一百五十元整": "t2.result.bill_amount",
                "十二月二十五号": "t2.result.due_date",
            },
        )

    def test_remote_auth_token_enforced(self):
        cfg = self._config(auth_token="secret-token")
        with UvicornServerThread(create_app(cfg)) as server:
            bad = RemoteASRStream(server.ws_url, sample_rate=cfg.sample_rate)
            with self.assertRaises(RemoteASRError):
                bad.start("s_unauth")
            bad.close()

            # correct token reaches ready and processes audio
            good = RemoteASRStream(
                server.ws_url, sample_rate=cfg.sample_rate, token="secret-token"
            )
            good.start("s_auth")
            try:
                results = []
                audio = tone_pcm(0.4) + silence_pcm(0.4)
                for i in range(0, len(audio), 1600):
                    results.extend(good.push_audio(audio[i : i + 1600]))
                results.extend(good.finish_stream())
                finals = [r for r in results if r.is_final]
                self.assertEqual(len(finals), 1)
                self.assertEqual(finals[0].text, "查一下尾号一二三四那张卡本期账单")
            finally:
                good.close()


if __name__ == "__main__":
    unittest.main()
