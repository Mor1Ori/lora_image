"""API and SQLite tests without model downloads or a GPU."""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import httpx

from backend.api import create_app
from backend.models import Generation, Result
from backend.store import Store
from backend.worker import process_one


class BackendTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        availability = patch("backend.api.available", return_value=True)
        self.available = availability.start()
        self.addCleanup(availability.stop)
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.store = Store(self.root)
        app = create_app(self.root, start_worker=False)
        self.lifespan = app.router.lifespan_context(app)
        await self.lifespan.__aenter__()
        self.addAsyncCleanup(self.lifespan.__aexit__, None, None, None)
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")
        self.addAsyncCleanup(self.client.aclose)

    async def post(self, **kwargs):
        response = await self.client.post("/jobs", json={"prompt": "  a bridge  ", **kwargs})
        self.assertEqual(response.status_code, 202, response.text)
        return response.json()

    async def test_validation_rejects_bad_requests_before_queue(self):
        for fields in ({"prompt": "   "}, {"prompt": "x" * 501}, {"mode": "video"}, {"steps": 0},
                       {"base_model": "../../custom"}, {"base_model": "unknown"},
                       {"style":"other"}, {"mode":"styles","ink_scale":0},
                       {"mode":"ghibli_compare", "style":"ink"},
                       {"reference_strength":0.4}, {"style":"background","mode":"lora","reference_strength":0.4},
                       {"mode":"ghibli_compare","steps":2,"reference_strength":0.4},
                       {"mode":"ghibli_compare","reference_strength":1.0},
                       {"mode":"styles","style":"ink"}, {"mode":"lora","ink_scale":0.5},
                       {"seed": -1}, {"seed": True}, {"steps": "20"}, {"steps": 101},
                       {"guidance_scale": 21}, {"lora_scale": -0.1}, {"lora_scale": 0},
                       {"mode": "baseline", "lora_scale": 1}, {"output_dir": "elsewhere"}):
            response = await self.client.post("/jobs", json={"prompt": "a cat", **fields})
            self.assertEqual(response.status_code, 422, fields)
        self.assertEqual((await self.client.get("/jobs")).json(), [])

    async def test_ink_availability_and_legacy_style(self):
        with patch("backend.api.ink_available", return_value=False):
            self.assertEqual((await self.post())["params"]["style"], "ghibli")
            for options in ({"mode": "styles"}, {"style": "ink"}):
                r = await self.client.post("/jobs", json={"prompt": "a tree", **options})
                self.assertEqual(r.status_code, 409)
        with patch("backend.api.ink_available", return_value=True):
            both = await self.post(mode="styles", ink_scale=0.5)
            self.assertEqual(both["params"]["ink_scale"], 0.5)
            self.assertEqual((await self.post(style="ink"))["params"]["style"], "ink")

    async def test_background_availability_and_compare(self):
        with patch("backend.api.background_available", return_value=False):
            for p in ({"style": "background"}, {"mode": "ghibli_compare"}):
                response = await self.client.post("/jobs", json={"prompt": "bridge", **p})
                self.assertEqual(response.status_code, 409)
        with patch("backend.api.background_available", return_value=True):
            compare = await self.post(mode="ghibli_compare", lora_scale=0.7)
            self.assertEqual(compare["params"]["lora_scale"], 0.7)
            self.assertEqual((await self.post(style="background"))["params"]["style"], "background")

    async def test_text_only_pairs_and_legacy_replay(self):
        with patch("backend.api.background_available", return_value=True), patch("backend.api.ink_available", return_value=True):
            for style in ("background", "ink"):
                rejected = await self.client.post("/jobs", json={"prompt":"bridge","style":style,"reference_strength":0.9})
                self.assertEqual(rejected.status_code, 422)
                current = await self.post(style=style)
                self.assertIsNone(current["params"]["reference_strength"])
                self.store.claim()
                self.store.fail(current["id"], "end")
        with patch("backend.api.background_available", return_value=True):
            for mode in ("ghibli_compare", "pair", "triplet"):
                job = self.store.enqueue(Generation(prompt="bridge", mode=mode,
                    style="ghibli" if mode=="ghibli_compare" else "background", reference_strength=0.4)).model_dump(mode="json")
                self.assertEqual(job["params"]["reference_strength"], 0.4)
                self.store.claim()
                self.store.fail(job["id"], "test retry")
                retry = (await self.client.post(f"/jobs/{job['id']}/retry")).json()
                self.assertEqual(retry["params"],job["params"])
                self.store.claim()
                self.store.fail(retry["id"], "end")
        self.assertIsNone(Generation(prompt="old job").reference_strength)

    async def test_filtered_page_total(self):
        for i in range(10):
            await self.post(batch="demo", seed=42 if i < 9 else 12)
        await self.post(batch="other", seed=42)
        path = "/jobs?include_total=true&batch=demo&seed=42&q=bridge&status=queued&limit=8"
        first = (await self.client.get(path)).json()
        last = (await self.client.get(path + "&offset=8")).json()
        self.assertEqual((first["total"], len(first["items"])), (9, 8))
        self.assertEqual((last["total"], len(last["items"])), (9, 1))
        self.assertEqual((await self.client.get(path + "&offset=16")).json(), {"total":9,"items":[]})
        self.assertEqual((await self.client.get(path + "&base_model=storybook")).json(), {"total":0,"items":[]})
        self.assertIsInstance((await self.client.get("/jobs")).json(), list)

    async def test_retired_base_read_only(self):
        old = self.store.enqueue(Generation(prompt="bridge",base_model="rv51"))
        self.store.claim()
        self.store.fail(old.id,"old")
        self.assertEqual((await self.client.get("/jobs?base_model=rv51")).json()[0]["id"],old.id)
        self.assertEqual((await self.client.post("/jobs",json={"base_model":"rv51","prompt":"bridge"})).status_code,422)
        self.assertEqual((await self.client.post(f"/jobs/{old.id}/retry")).status_code,409)

    async def test_style_policy(self):
        with patch("backend.api.background_available",return_value=True), patch("backend.api.ink_available",return_value=True):
            for base in ("sd15", "counterfeit25", "storybook"):
                for style in ("background", "ink"):
                    for scale, policy in ((0.01, "original"), (0.099, "original"), (0.1, "style_v2"), (1.0, "style_v2")):
                        j = await self.post(base_model=base, style=style, lora_scale=scale)
                        self.assertEqual(j["params"]["prompt"], "a bridge")
                        self.assertEqual(j["params"]["prompt_policy"], policy)
            mixed = Generation(prompt="a bridge", mode="styles", ink_scale=0.05)
            self.assertFalse(mixed.can_enhance("baseline"))
            self.assertTrue(mixed.can_enhance("lora"))
            self.assertFalse(mixed.can_enhance("ink"))
            self.assertEqual((await self.post(mode="baseline"))["params"]["prompt_policy"],"original")

    async def test_model_selection_legacy_filter_and_retry(self):
        catalogue = (await self.client.get("/models")).json()
        self.assertEqual([m["id"] for m in catalogue], ["sd15", "counterfeit25", "storybook"])
        old = await self.post()
        self.assertEqual(old["params"]["base_model"], "sd15")
        with self.store.connection() as db:
            db.execute("UPDATE jobs SET params=json_remove(params,'$.base_model') WHERE id=?", (old["id"],))
        other = await self.post(mode="triplet", base_model="storybook")
        self.assertEqual((await self.client.get("/jobs?base_model=sd15")).json(), [old])
        self.assertEqual((await self.client.get("/jobs?base_model=storybook&seed=42")).json(), [other])
        with self.store.connection() as db:
            db.execute("UPDATE jobs SET status='failed' WHERE id=?", (other["id"],))
        retry = "/jobs/" + other["id"] + "/retry"
        self.assertEqual((await self.client.post(retry)).json()["params"], other["params"])
        self.available.return_value = False
        self.assertEqual((await self.client.post(retry)).status_code, 409)
        self.assertEqual((await self.client.post("/jobs", json=other["params"])).status_code, 409)

    async def test_modes_history_and_pagination(self):
        pair = await self.post()
        base = await self.post(mode="baseline", seed=0)
        half = await self.post(mode="lora", lora_scale=0.5)
        self.assertEqual(pair["params"]["prompt"], "a bridge")
        self.assertEqual(pair["params"]["mode"], "pair")
        self.assertEqual([job["params"]["lora_scale"] for job in (pair, base, half)], [1.0, 0.0, 0.5])
        self.assertEqual((await self.client.get("/jobs?offset=1&limit=1")).json(), [base])
        self.assertEqual((await self.client.get("/jobs?limit=101")).status_code, 422)
        self.assertEqual((await self.client.get("/jobs?status=failed")).json(), [])
        self.assertEqual((await self.client.get("/jobs/bogus")).status_code, 404)
        self.assertEqual((await self.client.post("/jobs/bogus/retry")).status_code, 404)

    async def test_worker_failure_does_not_block_next_and_retry_is_a_new_job(self):
        first, second = await self.post(), await self.post(mode="baseline")
        url = "/jobs/" + first["id"]
        self.assertEqual((await self.client.post(url + "/retry")).status_code, 409)
        renderer = Mock()
        renderer.render.side_effect = [RuntimeError("synthetic error"), Result(model={}, images={})]
        with self.assertLogs("backend.worker", level="ERROR"):
            self.assertTrue(process_one(self.store, renderer))
        renderer.reset.assert_called_once()
        self.assertTrue(process_one(self.store, renderer))
        self.assertFalse(process_one(self.store, renderer))
        failed = (await self.client.get(url)).json()
        self.assertEqual(failed["status"], "failed")
        self.assertIn("synthetic error", failed["error"])
        self.assertEqual((await self.client.get("/jobs?status=succeeded")).json()[0]["id"], second["id"])
        retry = (await self.client.post(url + "/retry")).json()
        self.assertNotEqual(retry["id"], first["id"])
        self.assertEqual(retry["parent_id"], first["id"])
        self.assertEqual(retry["params"], first["params"])
        self.assertEqual((await self.client.get(url)).json(), failed)

    async def test_recover_only_running_and_preserve_order(self):
        first, second, third = await self.post(), await self.post(), await self.post()
        self.assertEqual(self.store.claim().id, first["id"])
        self.store.update_progress(first["id"], "baseline", 23)
        recovered = Store(self.root)
        recovered.initialize()
        self.assertEqual(recovered.get(first["id"]).progress, 23)
        self.assertEqual(recovered.recover(), 1)
        self.assertEqual(recovered.recover(), 0)
        self.assertEqual(recovered.get(first["id"]).status, "interrupted")
        self.assertEqual(recovered.claim().id, second["id"])
        self.assertEqual(recovered.claim().id, third["id"])

    async def test_only_completed_job_images_are_served(self):
        job = await self.post(mode="baseline")
        key = job["id"]
        url = f"/jobs/{key}/images/baseline"
        self.store.claim()
        path = self.root / "jobs" / key / "baseline.png"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"test payload")
        self.assertEqual((await self.client.get(url)).status_code, 404)
        image = dict(url=url, file=f"jobs/{key}/baseline.png", sha256="example",
                     seconds=1, peak_cuda_allocated_bytes=1, peak_cuda_reserved_bytes=1, stats={})
        self.store.finish(key, Result(model={}, images={"baseline": image}))
        response = await self.client.get(url)
        self.assertEqual(response.content, path.read_bytes())
        self.assertEqual(response.headers["content-type"], "image/png")
        self.assertEqual((await self.client.get(f"/jobs/{key}/images/lora")).status_code, 404)
        self.assertEqual((await self.client.get(f"/jobs/{key}/images/request.json")).status_code, 422)
        path.unlink()
        self.assertEqual((await self.client.get(url)).status_code, 404)

    async def test_atomic_claims_across_concurrent_connections(self):
        ids = {self.store.enqueue(Generation(prompt=f"house {n}")).id for n in range(12)}
        with ThreadPoolExecutor(max_workers=4) as pool:
            claims = list(pool.map(lambda _: self.store.claim(), range(16)))
        claimed = [job.id for job in claims if job]
        self.assertCountEqual(claimed, ids)

    async def test_worker_process_restarts_and_recovers_abandoned_row(self):
        app = create_app(self.root)
        async with app.router.lifespan_context(app):
            original = app.state.worker
            self.assertTrue(original.is_alive())
            with self.store.connection() as db:
                db.execute("""INSERT INTO jobs(id, params, created_at, status)
                           VALUES('stale', ?, '2026-12-13', 'running')""",
                           (Generation(prompt="old job").model_dump_json(),))
            # Only terminate the test's own idle child, never a production worker.
            with self.assertLogs("backend.api", level="ERROR"):
                original.terminate()
                for _ in range(150):
                    if self.store.get("stale").status == "interrupted":
                        break
                    await asyncio.sleep(0.1)
            self.assertIsNot(app.state.worker, original)
            self.assertTrue(app.state.worker.is_alive())
            self.assertEqual(self.store.get("stale").status, "interrupted")
