"""CPU-only checks for image measurements, blind reviews and self-contained exports."""
import csv
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import httpx
import numpy as np
from PIL import Image

from backend.api import create_app
from backend.models import Generation, Result
from backend.store import Store
from scripts.image_metrics import compute_metrics, heatmap, load_rgb
from scripts.run_image_eval import plan, PROTOCOL
from scripts.collect_image_eval import summarize


class MetricsTests(unittest.TestCase):
    def test_fixed_protocol_and_pilot(self):
        cfg = json.loads(PROTOCOL.read_text(encoding="utf-8"))
        cases = list(plan(cfg))
        trial = list(plan(cfg, pilot=True))
        self.assertEqual(len(cases), 60)
        self.assertEqual(len({(p["id"], j.seed) for p, j in cases}), 60)
        self.assertEqual([(p["id"], j.seed) for p, j in trial],
                         [(k+"01", 42) for k in "NBIAR"])
        self.assertTrue(all(j.mode == "triplet" and j.lora_scale == 1 for p, j in cases))
        with self.assertRaises(ValueError):
            Generation(mode="triplet", prompt="a cottage", lora_scale=0.5)

    def test_paired_aggregation_by_prompt(self):
        cfg = json.loads(PROTOCOL.read_text(encoding="utf-8"))
        rows = [dict(condition=c, prompt_id=p["id"], category=p["category"], seed=j.seed,
                     clip_delta=-0.03 if j.seed == 42 else 0., pixel_mae=0.1,
                     delta_saturation=0., delta_contrast=0., delta_brightness=0., delta_edge_strength=0.)
                for p, j in plan(cfg) for c in ("half", "full")]
        questions, groups = summarize(rows)
        self.assertEqual((len(questions), len(groups)), (40, 12))
        self.assertEqual(groups[0]["clip_decreased_prompts"], 4)
        self.assertEqual(groups[-1]["pairs"], 60)
        self.assertAlmostEqual(groups[-1]["clip_delta_mean"], -0.01)
        self.assertEqual(groups[-1]["clip_delta_sd"], 0)
        with self.assertRaises(AssertionError):
            summarize(rows[:-1])

    def test_same_image_zero_and_known_difference(self):
        a = np.zeros((8, 8, 3), dtype=np.float32)
        self.assertTrue(all(v == 0 for v in compute_metrics(a, a)["delta"].values()))
        d = compute_metrics(a, a + 1)["delta"]
        self.assertEqual(d["mean_abs_pixel_diff"], 1)
        self.assertEqual(d["brightness"], 1)
        self.assertEqual(d["saturation"], 0)
        self.assertEqual(d["edge_strength"], 0)
        self.assertNotEqual(heatmap(a, a).getpixel((0, 0)), heatmap(a, a+1).getpixel((0, 0)))

    def test_historical_pairs(self):
        root = Path(__file__).resolve().parents[1] / "artifacts"
        for suffix, index, expected in [
            ("", 0, (0.216375, 0.022243, -0.058733, 0.184127, 0.002273)),
            ("_extra", 0, (0.114135, -0.021874, -0.012131, -0.075422, 0.000361)),
            ("_extra", 1, (0.091069, -0.014592, -0.010930, 0.045209, -0.004153)),
        ]:
            paths = [root / ("local_sd15_validation" + suffix) / k / f"prompt_{index:02d}.png"
                     for k in ("baseline", "lora")]
            if not all(path.exists() for path in paths):
                self.skipTest("Old local validation pictures unavailable")
            delta = compute_metrics(*map(load_rgb, paths))["delta"]
            for key, number in zip(("mean_abs_pixel_diff", "brightness", "contrast", "saturation", "edge_strength"), expected):
                self.assertAlmostEqual(delta[key], number, delta=1e-6)


class ReviewTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.store = Store(self.root)
        app = create_app(self.root, start_worker=False)
        lifecycle = app.router.lifespan_context(app)
        await lifecycle.__aenter__()
        self.addAsyncCleanup(lifecycle.__aexit__, None, None, None)
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost")
        self.addAsyncCleanup(self.client.aclose)
        self.key = self.create_job()
        self.path = "/jobs/" + self.key

    def create_job(self, mode="pair", style="ghibli", **kwargs):
        job = self.store.enqueue(Generation(prompt="=calculation", batch="测试一", mode=mode, style=style, **kwargs))
        self.store.claim()
        folder = self.root / "jobs" / job.id
        folder.mkdir(parents=True)
        images = {}
        kinds = {"pair": ["baseline", "lora"], "triplet": ["baseline", "half", "lora"],
                 "styles": ["baseline", "lora", "ink"], "ghibli_compare": ["baseline","lora","background"]}
        for kind in kinds.get(mode, [mode]):
            path = folder / (kind + ".png")
            colors = {"baseline":"black", "half":"white", "lora":"red","ink":"gray","background":"yellow"}
            Image.new("RGB", (12, 12), colors[kind]).save(path)
            images[kind] = dict(url=f"/jobs/{job.id}/images/{kind}", file=path.name,
                                scale={"baseline":0., "half":0.5}.get(kind,1.0),
                                clip_cosine={"baseline":0.25, "half":0.27, "lora":0.24,"ink":0.28,"background":0.31}[kind],
                                sha256=hashlib.sha256(path.read_bytes()).hexdigest(), seconds=0.1,
                                peak_cuda_allocated_bytes=1, peak_cuda_reserved_bytes=1, stats={})
        # Simulate a pre-existing job with no precomputed metrics.
        self.store.finish(job.id, Result(model={}, images=images))
        return job.id

    async def test_delete_one_job_and_associated_reviews(self):
        other = self.create_job()
        token = (await self.client.post(self.path + "/blind")).json()["token"]
        response = await self.client.delete(self.path)
        self.assertEqual(response.json(), {"files_removed": True})
        self.assertFalse((self.root / "jobs" / self.key).exists())
        self.assertTrue((self.root / "jobs" / other / "baseline.png").is_file())
        self.assertEqual((await self.client.get("/blind/" + token)).status_code, 404)
        self.assertEqual((await self.client.get(self.path)).status_code, 404)
        self.assertEqual((await self.client.delete(self.path)).status_code, 404)
        with self.store.connection() as db:
            self.assertEqual(db.execute("SELECT count(*) FROM reviews").fetchone()[0], 0)
        self.assertEqual([j.id for j in self.store.history(None, 10, 0)], [other])

    async def test_delete_protects_pending_and_handles_missing_folder(self):
        job = self.store.enqueue(Generation(prompt="pending"))
        path = "/jobs/" + job.id
        self.assertEqual((await self.client.delete(path)).status_code, 409)
        self.store.claim()
        self.assertEqual((await self.client.delete(path)).status_code, 409)
        self.store.fail(job.id, "test")
        self.assertEqual((await self.client.delete(path)).status_code, 200)
        self.assertIsNotNone(self.store.get(self.key))

    async def test_blind_slots_and_one_time_submit(self):
        client = self.client
        token = (await client.post(self.path + "/blind")).json()["token"]
        path = "/blind/" + token
        before = (await client.get(path)).json()
        self.assertEqual(set(before), {"prompt", "images"})
        self.assertEqual(before, (await client.get(path)).json())
        images = []
        for url in before["images"]:
            self.assertNotIn(self.key, url)
            response = await client.get(url)
            self.assertNotIn("content-disposition", response.headers)
            images.append(response.content)
        self.assertNotEqual(images[0], images[1])
        score = dict(style=1, semantic=2, structure=3, cleanliness=4)
        params = dict(token=token, reviewer="R01", ratings=[score])
        self.assertEqual((await client.post("/reviews", json=params)).status_code, 422)
        params["ratings"].append(dict(score, style=6))
        self.assertEqual((await client.post("/reviews", json=params)).status_code, 422)
        params["ratings"][1]["style"] = 5
        after = (await client.post("/reviews", json=params)).json()
        self.assertEqual(after, (await client.get(path)).json())
        for i, kind in enumerate(after["review"]["order"]):
            self.assertEqual(images[i], (await client.get(self.path+"/images/"+kind)).content)
            self.assertEqual(after["review"]["ratings"][kind], params["ratings"][i])
        self.assertEqual((await client.post("/reviews", json=params)).status_code, 409)
        self.assertEqual(len((await client.get(self.path + "/reviews")).json()), 1)
        self.assertEqual((await client.get(path+"/images/-1")).status_code, 404)

    async def test_background_compare_blind_and_export(self):
        key = self.create_job("ghibli_compare")
        root = "/jobs/" + key
        token = (await self.client.post(root+"/blind")).json()["token"]
        view = (await self.client.get("/blind/"+token)).json()
        self.assertEqual(set(view), {"prompt","images"})
        scores = [dict(style=i, semantic=4, structure=3, cleanliness=4) for i in (1,2,3)]
        result = (await self.client.post("/reviews", json=dict(token=token, reviewer="TEST", ratings=scores))).json()
        self.assertEqual(result["rubric"], "compare")
        self.assertEqual(set(result["review"]["order"]), {"baseline", "lora", "background"})
        ink = await self.client.get(root+"/heatmap?target=ink")
        self.assertEqual(ink.status_code, 409)
        third = await self.client.get(root+"/heatmap?target=background")
        self.assertEqual(third.status_code, 200)
        with ZipFile(io.BytesIO((await self.client.get(f"/experiments/{key}/export")).content)) as z:
            self.assertEqual(z.read("heatmap_background.png"), third.content)
            images = list(csv.DictReader(io.StringIO(z.read("images.csv").decode("utf-8-sig"))))
            self.assertEqual([r["style"] for r in images], ["none","ghibli","background"])
            self.assertAlmostEqual(float(images[-1]["brightness"]), 2/3, places=6)
            self.assertAlmostEqual(float(images[-1]["clip_delta"]), 0.06)

    async def test_reference_provenance_export_and_blind(self):
        for mode, style in [("ghibli_compare","ghibli"), ("triplet","background"), ("pair","ink"), ("pair","background")]:
            strength = 0.9 if mode == "pair" else 0.4
            key = self.create_job(mode,style,reference_strength=strength)
            token = (await self.client.post(f"/jobs/{key}/blind")).json()["token"]
            view = (await self.client.get("/blind/"+token)).json()
            if style == "ink":
                self.assertEqual(view.pop("rubric"), "ink")
            self.assertEqual(set(view), {"prompt","images"})
            with ZipFile(io.BytesIO((await self.client.get(f"/experiments/{key}/export")).content)) as z:
                rows = list(csv.DictReader(io.StringIO(z.read("images.csv").decode("utf-8-sig"))))
                for row in rows:
                    redraw = row["condition"] != "baseline" and (mode != "ghibli_compare" or row["condition"] == "background")
                    self.assertEqual(row["reference_strength"], str(strength) if redraw else "")
                    self.assertEqual(row["pipeline"], "img2img" if redraw else "txt2img")
                    self.assertEqual(row["reference_sha256"],rows[0]["sha256"] if redraw else "")
                    self.assertEqual(row["redraw_steps"], str(int(20 * strength)) if redraw else "")

    async def test_styles_rubrics_heatmap_and_export(self):
        key = self.create_job("styles")
        path = f"/jobs/{key}"
        client = self.client
        single = self.create_job("triplet", "ink")
        single_token = (await client.post(f"/jobs/{single}/blind")).json()["token"]
        self.assertEqual((await client.get("/blind/"+single_token)).json()["rubric"], "ink")
        token = (await client.post(path+"/blind")).json()["token"]
        view = (await client.get("/blind/"+token)).json()
        self.assertEqual(set(view), {"prompt", "images", "rubric"})
        self.assertEqual(view["rubric"], "both")
        self.assertEqual((await client.get(path+"/heatmap?target=half")).status_code, 409)
        ink = (await client.get(path+"/heatmap?target=ink")).content
        self.assertNotEqual(ink, (await client.get(path+"/heatmap")).content)
        scores = [dict(style=i, semantic=3, structure=4, cleanliness=5) for i in (1,2,3)]
        submission = dict(token=token, reviewer="TEST", ratings=scores)
        self.assertEqual((await client.post("/reviews", json=submission)).status_code, 422)
        for i, item in enumerate(scores):
            item["ink_style"] = 5-i
        saved = (await client.post("/reviews", json=submission)).json()["review"]
        for i, kind in enumerate(saved["order"]):
            self.assertEqual(saved["ratings"][kind], scores[i])
        with ZipFile(io.BytesIO((await client.get(f"/experiments/{key}/export")).content)) as z:
            self.assertEqual(z.read("heatmap_ink.png"), ink)
            images = list(csv.DictReader(io.StringIO(z.read("images.csv").decode("utf-8-sig"))))
            self.assertEqual([r["style"] for r in images], ["none","ghibli","ink"])
            self.assertAlmostEqual(float(images[-1]["brightness"]),128/255,places=6)
            reviews = list(csv.DictReader(io.StringIO(z.read("reviews.csv").decode("utf-8-sig"))))
            self.assertEqual([int(r["ink_style"]) for r in reviews], [5,4,3])

    async def test_triplet_mapping_scores_and_export(self):
        key = self.create_job("triplet")
        client = self.client
        root = f"/jobs/{key}"
        half = (await client.get(root+"/heatmap?target=half")).content
        full = (await client.get(root+"/heatmap")).content
        self.assertNotEqual(half, full)
        self.assertEqual((await client.get(self.path+"/heatmap?target=half")).status_code, 409)
        token = (await client.post(root+"/blind")).json()["token"]
        view = (await client.get("/blind/"+token)).json()
        self.assertEqual(set(view), {"images", "prompt"})
        self.assertEqual(view["images"], [f"/blind/{token}/images/{i}" for i in range(3)])
        scores = [dict(style=i, semantic=2, structure=3, cleanliness=4) for i in (3,4,5)]
        submission = {"token":token, "reviewer":"TEST", "ratings":scores}
        saved = (await client.post("/reviews", json=submission)).json()["review"]
        self.assertEqual(set(saved["order"]), {"baseline", "half", "lora"})
        for i, kind in enumerate(saved["order"]):
            self.assertEqual(saved["ratings"][kind], scores[i])
        with ZipFile(io.BytesIO((await client.get(f"/experiments/{key}/export")).content)) as z:
            self.assertEqual(z.read("heatmap_half.png"), half)
            self.assertEqual(z.read("heatmap.png"), full)
            def rows(name):
                return list(csv.DictReader(io.StringIO(z.read(name).decode("utf-8-sig"))))
            images = rows("images.csv")
            self.assertEqual([float(r["scale"]) for r in images], [0, 0.5, 1])
            self.assertAlmostEqual(float(images[1]["clip_delta"]), 0.02)
            self.assertAlmostEqual(float(images[2]["clip_delta"]), -0.01)
            self.assertEqual(float(images[1]["brightness"]), 1)
            self.assertEqual([r["slot"] for r in rows("reviews.csv")], list("ABC"))
            self.assertEqual([r["condition"] for r in rows("reviews.csv")], saved["order"])

    async def test_filters_and_export(self):
        client = self.client
        self.assertEqual((await client.get("/batches")).json(), ["测试一"])
        self.assertEqual((await client.get("/jobs?batch=unknown")).json(), [])
        self.assertEqual((await client.get("/jobs?seed=0")).json(), [])
        self.assertEqual((await client.get("/jobs?seed=-1")).status_code, 422)
        self.assertEqual((await client.get("/jobs?seed=42&q=calcul")).json()[0]["id"], self.key)
        self.assertEqual(len((await client.get("/jobs?q=CALCUL")).json()), 1)
        self.assertEqual(len((await client.get("/jobs?q="+self.key[:8])).json()), 1)
        self.assertAlmostEqual((await client.get(self.path+"/metrics")).json()["metrics"]["delta"]["mean_abs_pixel_diff"], 1/3)
        response = await client.get("/experiments/"+self.key+"/export")
        with ZipFile(io.BytesIO(response.content)) as z:
            self.assertIsNone(z.testzip())
            job = json.loads(z.read("job.json"))
            self.assertEqual(job["params"]["prompt"], "=calculation")
            rows = list(csv.DictReader(io.StringIO(z.read("images.csv").decode("utf-8-sig"))))
            self.assertEqual(len(rows), 2)
            for row in rows:
                self.assertEqual(row["job_id"], self.key)
                self.assertEqual(row["prompt"], "'=calculation")
                self.assertEqual(hashlib.sha256(z.read(row["file"])).hexdigest(), row["sha256"])
            self.assertEqual(z.read("heatmap.png"), (await client.get(self.path+"/heatmap")).content)
            self.assertEqual(len(z.read("metrics.csv").splitlines()), 6)

    async def test_single_image_and_integrity(self):
        single = self.create_job("lora")
        self.assertEqual((await self.client.get("/jobs/"+single+"/heatmap")).status_code, 409)
        export = "/experiments/"+single+"/export"
        with ZipFile(io.BytesIO((await self.client.get(export)).content)) as z:
            self.assertNotIn("heatmap.png", z.namelist())
            self.assertIn("images/lora.png", z.namelist())
        image = self.root / "jobs" / single / "lora.png"
        image.write_bytes(b"changed")
        self.assertEqual((await self.client.get(export)).status_code, 409)
        image.unlink()
        self.assertEqual((await self.client.get(export)).status_code, 404)
