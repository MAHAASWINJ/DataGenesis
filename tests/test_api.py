import io
import zipfile

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from datagenesis import jobs, service
from datagenesis.api.app import app
from datagenesis.db.session import migrate


@pytest.fixture(scope="module")
def client(root):
    migrate()
    service.import_dataset("digits")
    with TestClient(app) as c:
        yield c


def drain():
    while jobs.run_one():
        pass


def test_health_and_docs(client):
    assert client.get("/api/health").json()["status"] == "ok"
    assert "/api/evolutions" in client.get("/openapi.json").json()["paths"]
    assert client.get("/api/nothing").status_code == 404


def test_dataset_endpoints(client, root):
    assert client.get("/api/datasets").json()[0]["root_version"] == root.id
    assert client.get(f"/api/versions/{root.id}/profile").json()["counts"] == root.counts
    page = client.get(f"/api/versions/{root.id}/samples", params={"label": 3, "limit": 5}).json()
    assert page["total"] > 5 and {i["label"] for i in page["items"]} == {3}
    img = client.get(f"/api/versions/{root.id}/images/{page['items'][0]['sample_id']}")
    assert Image.open(io.BytesIO(img.content)).size == (16, 16)
    assert client.post(f"/api/versions/{root.id}/verify").json() == {"status": "ok"}


@pytest.mark.parametrize(("url", "code"), [
    ("/api/versions/nope", 404), ("/api/experiments/nope", 404), ("/api/evolutions/nope", 404), ("/api/jobs/9999", 404),
    ("/api/evolutions/..%2f..%2fx/rounds/1/analysis", 404), ("/api/experiments?limit=0", 422),
])
def test_errors(client, url, code):
    assert client.get(url).status_code == code


def test_evolution_through_the_api(client, tiny_evolution):
    assert client.post("/api/evolutions", json={"dataset": "digits", "config": {"rounds": -1}}).status_code == 422
    job = client.post("/api/evolutions", json={"dataset": "digits", "config": tiny_evolution.model_dump()}).json()["job"]
    drain()
    j = client.get(f"/api/jobs/{job}").json()
    assert j["status"] == "finished", j["error"]
    run = client.get(f"/api/evolutions/{j['result']['run']}").json()
    assert len(run["rounds"]) == 3 and run["test"]["macro_f1"] >= 0
    base = f"/api/evolutions/{run['id']}/rounds/2"
    a = client.get(f"{base}/analysis").json()
    assert sum(a["histograms"]["noise"]["selected"]) == a["reasons"]["selected"]
    s = client.get(f"{base}/samples", params={"reason": "selected", "sort": "utility"}).json()
    u = [i["utility"] for i in s["items"]]
    assert u == sorted(u, reverse=True)
    first, last = run["rounds"][0]["version"], run["rounds"][-1]["version"]
    assert client.get("/api/compare", params={"a": first, "b": last}).json()["added"] > 0
    assert client.post("/api/datasets/digits/rollback", json={"version": first}).json() == {"head": first}
    assert [v["id"] for v in client.get("/api/datasets/digits/versions").json() if v["head"]] == [first]
    o = client.get("/api/overview").json()
    assert o["evolution_runs"] >= 1 and o["latest"]["val_macro_f1"] is not None


def test_upload(client):
    r, buf = np.random.default_rng(0), io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for c in ("x", "y"):
            for i in range(15):
                b = io.BytesIO()
                Image.fromarray(r.integers(0, 256, (16, 16, 3), np.uint8)).save(b, "PNG")
                z.writestr(f"my/{c}/{i}.png", b.getvalue())
    res = client.post("/api/datasets/upload", data={"name": "mine", "image_size": 16}, files={"file": ("a.zip", buf.getvalue())})
    drain()
    assert client.get(f"/api/jobs/{res.json()['job']}").json()["status"] == "finished"
    assert "mine" in [d["name"] for d in client.get("/api/datasets").json()]
    bad = client.post("/api/datasets/upload", data={"name": "bad"}, files={"file": ("a.zip", b"nope")})
    assert bad.status_code == 422
    assert client.post("/api/datasets/upload", data={"name": "../x"}, files={"file": ("a.zip", b"")}).status_code == 422


def test_cancel(client, root):
    job = client.post("/api/experiments", json={"version": root.id}).json()["job"]
    client.post(f"/api/jobs/{job}/cancel")
    assert client.get(f"/api/jobs/{job}").json()["status"] == "cancelled"
    assert client.post(f"/api/jobs/{job}/cancel").status_code == 422
