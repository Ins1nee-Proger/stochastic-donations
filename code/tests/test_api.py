import time
import warnings

import pytest

warnings.filterwarnings("ignore", category=DeprecationWarning)
from fastapi.testclient import TestClient

from api.main import app

@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DONATION_SCENARIOS_DIR", str(tmp_path))     # сценарії пишемо в тимчасову папку
    return TestClient(app)

def config(p=0.01, n=10_000, **amount):
    amount = amount or {"type": "normal", "mu": 500, "sigma": 250, "min_amount": 1}
    return {"n_actors": n, "steps_per_day": 1, "activity": {"type": "constant", "level": 1.0},
            "groups": [{"name": "всі", "share": 1.0, "p_donate": p, "amount": amount}]}

def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert "x-process-time" in r.headers

def test_root_redirects_to_docs(client):
    r = client.get("/", follow_redirects=False)
    assert r.status_code == 307 and r.headers["location"] == "/docs"

def test_openapi_lists_all_routes(client):
    paths = client.get("/openapi.json").json()["paths"]
    for p in ("/api/simulations", "/api/series", "/api/comparisons", "/api/calibrations",
              "/api/calibrations/{job_id}", "/api/scenarios/{name}"):
        assert p in paths

def test_config_check_returns_expected_values(client):
    r = client.post("/api/configs/check", json=config())
    assert r.status_code == 200
    g = r.json()["groups"][0]
    assert g["size"] == 10_000 and g["donations_per_day"] == pytest.approx(100)

@pytest.mark.parametrize("bad, fragment", [
    ({"p_donate": 1.5}, "p_donate"),
    ({"share": 0.5}, "частки груп"),
    ({"amount": {"type": "uniform"}}, "amount"),
    ({"amount": {"type": "discrete", "values": [100, 200], "probs": [0.5]}}, "однакової довжини"),
])
def test_invalid_config_is_rejected_with_422(client, bad, fragment):
    cfg = config()
    cfg["groups"][0].update(bad)
    r = client.post("/api/configs/check", json=cfg)
    assert r.status_code == 422
    assert fragment in r.text

def test_duplicate_group_names_rejected(client):
    cfg = config()
    g = dict(cfg["groups"][0], share=0.5)
    cfg["groups"] = [g, dict(g)]
    r = client.post("/api/configs/check", json=cfg)
    assert r.status_code == 422 and "різними" in r.text

def test_simulation_shape_and_reproducibility(client):
    body = {"config": config(), "n_days": 60, "seed": 7, "start_date": "2024-03-01"}
    a, b = client.post("/api/simulations", json=body).json(), client.post("/api/simulations", json=body).json()
    assert len(a["total"]) == len(a["dates"]) == 60
    assert a["dates"][0] == "2024-03-01"
    assert a["total"] == b["total"]                          # однакове зерно -> однаковий ряд
    c = client.post("/api/simulations", json={**body, "seed": 8}).json()
    assert a["total"] != c["total"]

def test_simulation_matches_theory(client):
    r = client.post("/api/simulations", json={"config": config(), "n_days": 2000, "seed": 1}).json()
    th = r["theory"]
    assert r["stats"]["mean"] == pytest.approx(th["mean"], rel=0.01)
    assert r["stats"]["std"] == pytest.approx(th["std"], rel=0.05)

def test_random_seed_is_reported(client):
    r = client.post("/api/simulations", json={"config": config(), "n_days": 5}).json()
    assert isinstance(r["seed"], int)

def test_weekly_activity_follows_calendar(client):
    cfg = config()
    cfg["activity"] = {"type": "weekly", "weights": [1, 1, 1, 1, 1, 2, 3], "start_weekday": 0}
    r = client.post("/api/simulations", json={"config": cfg, "n_days": 3, "seed": 1, "start_date": "2024-03-02"})
    assert r.json()["activity"] == [2.0, 3.0, 1.0]
    assert r.json()["theory"] is None

def test_too_heavy_request_needs_fast_mode(client):
    body = {"config": config(p=1.0, n=1_000_000), "n_days": 100, "seed": 1}
    assert client.post("/api/simulations", json=body).status_code == 422
    r = client.post("/api/simulations", json={**body, "fast": True})
    assert r.status_code == 200

def test_upload_transaction_log(client):
    csv = "Дата;Сума\n01.03.2024 10:15;200,00\n01.03.2024 11:00;300,50\n03.03.2024 09:00;100\n"
    r = client.post("/api/series", files={"file": ("log.csv", csv.encode("utf-8"), "text/csv")})
    assert r.status_code == 200
    d = r.json()
    assert d["dates"] == ["2024-03-01", "2024-03-02", "2024-03-03"]
    assert d["values"] == [500.5, 0.0, 100.0]                # пропущений день заповнено нулем

def test_upload_rejects_unknown_format(client):
    r = client.post("/api/series", files={"file": ("x.pdf", b"%PDF", "application/pdf")})
    assert r.status_code == 415

def test_upload_rejects_bad_columns(client):
    r = client.post("/api/series", files={"file": ("x.csv", b"a,b\n1,2\n", "text/csv")})
    assert r.status_code == 422

def test_comparison_of_identical_series_is_zero(client):
    s = [100.0, 250.0, 175.0, 300.0, 90.0, 410.0, 220.0, 130.0]
    d = client.post("/api/comparisons", json={"target": s, "model": s}).json()
    assert d["stats_distance"] == pytest.approx(0) and d["ks_distance"] == 0 and d["wasserstein"] == 0

def test_scenario_crud(client):
    assert client.get("/api/scenarios").json() == []
    assert client.put("/api/scenarios/мій сценарій", json=config()).status_code == 201
    assert client.put("/api/scenarios/мій сценарій", json=config(p=0.02)).status_code == 200
    assert client.get("/api/scenarios/мій сценарій").json()["groups"][0]["p_donate"] == 0.02
    assert [s["name"] for s in client.get("/api/scenarios").json()] == ["мій сценарій"]
    assert client.delete("/api/scenarios/мій сценарій").status_code == 204
    assert client.get("/api/scenarios/мій сценарій").status_code == 404

@pytest.mark.parametrize("name", ["..%2F..%2Fsecret", "a.b", "con:x"])
def test_scenario_name_cannot_escape_folder(client, name):
    r = client.put(f"/api/scenarios/{name}", json=config())
    assert r.status_code in (400, 404)

def wait(client, job_id, timeout=120):
    t0 = time.time()
    while time.time() - t0 < timeout:
        job = client.get(f"/api/calibrations/{job_id}").json()
        if job["status"] not in ("queued", "running"):
            return job
        time.sleep(0.2)
    raise TimeoutError

def test_calibration_recovers_known_parameter(client):
    target = client.post("/api/simulations", json={"config": config(p=0.012), "n_days": 365, "seed": 777}).json()
    body = {"config": config(p=0.004), "target": target["total"],
            "parameters": [{"id": "g0_p", "low": 0.001, "high": 0.1, "log_scale": True}],
            "keys": ["mean", "std"], "n_iter": 8, "pop_size": 12, "n_reps": 1}
    r = client.post("/api/calibrations", json=body)
    assert r.status_code == 202
    assert r.headers["location"] == f"/api/calibrations/{r.json()['id']}"
    job = wait(client, r.json()["id"])
    assert job["status"] == "done" and job["progress"] == 1.0
    found = job["result"]["params"][0]["found"]
    assert found == pytest.approx(0.012, rel=0.05)
    assert job["result"]["config"]["groups"][0]["p_donate"] == pytest.approx(found)

def test_calibration_unknown_parameter_rejected(client):
    body = {"config": config(), "target": [1.0] * 30, "parameters": [{"id": "nope", "low": 0, "high": 1}]}
    assert client.post("/api/calibrations", json=body).status_code == 422

def test_calibration_cancel(client):
    body = {"config": config(), "target": [50_000.0 + i for i in range(365)],
            "parameters": [{"id": "g0_p", "low": 0.001, "high": 0.1, "log_scale": True}],
            "n_iter": 200, "pop_size": 200, "n_reps": 3}
    job_id = client.post("/api/calibrations", json=body).json()["id"]
    assert client.delete(f"/api/calibrations/{job_id}").status_code == 200
    assert wait(client, job_id)["status"] == "cancelled"

def test_unknown_job_is_404(client):
    assert client.get("/api/calibrations/doesnotexist").status_code == 404
