import io
import json
import os
import tempfile
import unittest
import wave
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from fastapi import FastAPI
from fastapi.testclient import TestClient
import contributions as library


class ContributionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "library"
        for context in (patch.object(library, "ROOT", self.root),
                        patch.dict(os.environ, DATASET_DOWNLOAD_TOKEN="x"*40)):
            context.start()
            self.addCleanup(context.stop)
        app = FastAPI()
        app.include_router(library.router)
        self.api = TestClient(app)
        self.id = str(uuid4())
        self.user = str(uuid4())
        self.data = self.wav(1)

    @staticmethod
    def wav(seconds):
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as w:
            w.setparams((1, 2, 48000, 0, "NONE", ""))
            w.writeframes(bytes(96000 * seconds))
        return buffer.getvalue()

    def post(self, data=None, **options):
        params = dict(category="cough", platform="iOS", participant=self.user,
                      consent="v1", clip=self.id)
        params.update(options)
        return self.api.post("/dataset/samples", params=params,
                             headers={"Content-Type": "audio/wav"},
                             content=self.data if data is None else data)

    def test_roundtrip(self):
        self.assertEqual(self.post().status_code, 200)
        self.assertTrue(self.post().json()["duplicate"])
        self.assertEqual(self.post(self.wav(2)).status_code, 409)
        other = str(uuid4())
        self.assertEqual(self.post(self.wav(30), platform="Android", clip=other,
                                   category="speech").status_code, 200)
        self.assertEqual(self.api.get("/dataset/download").status_code, 401)
        reply = self.api.get("/dataset/download", headers={"Authorization": "Bearer "+"x"*40})
        self.assertEqual(reply.headers["X-Dataset-Clips"], "2")
        with zipfile.ZipFile(io.BytesIO(reply.content)) as archive:
            self.assertIsNone(archive.testzip())
            self.assertEqual(archive.read(f"iOS/cough/{self.id}/audio.wav"), self.data)
            label = json.loads(archive.read(f"Android/non_cough/{other}/label.json"))
            self.assertEqual(label["category"], "speech")
            self.assertFalse(label["verified"])

    def test_invalid(self):
        for params in ({"platform": "../"}, {"category": "xxx"}, {"consent": ""}, {"clip": "abc"}):
            self.assertEqual(self.post(**params).status_code, 422)
        self.assertEqual(self.post(b"bad").status_code, 422)
        self.assertEqual(self.post(self.data[:-32]).status_code, 422)
        self.assertEqual(self.post(self.wav(31)).status_code, 422)
        self.assertEqual(self.post(bytes(library.MAX_BODY+1)).status_code, 413)
        self.assertFalse(self.root.exists())

    def test_race(self):
        with patch.object(library, "LIMIT", 180000), ThreadPoolExecutor(2) as pool:
            codes = list(pool.map(lambda i: self.post(clip=str(uuid4())).status_code, range(2)))
            self.assertEqual(sorted(codes), [200, 507])
            self.assertLessEqual(library.inventory()[0], library.LIMIT)
            self.assertEqual(len(list(self.root.rglob("audio.wav"))), 1)

    def test_metadata_and_reserve(self):
        for key, value in (("LIMIT", len(self.data)+9000), ("RESERVE", 10**18)):
            with patch.object(library, key, value):
                self.assertEqual(self.post().status_code, 507)
                self.assertFalse(list(self.root.rglob("audio.wav")))
