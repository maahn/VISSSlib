import asyncio
import shutil
import sys
import time
from unittest import mock

import pytest

aiohttp = pytest.importorskip("aiohttp")
from aiohttp.test_utils import TestClient, TestServer  # noqa: E402
from VISSSlib import status  # noqa: E402
from VISSSlib.ui import app as uiApp  # noqa: E402
from VISSSlib.ui import auth, executor, jobs  # noqa: E402
from VISSSlib.ui import settings as uiSettings  # noqa: E402

from helpers import get_test_data_path, readTestSettings  # noqa: E402


@pytest.fixture
def deployment(tmp_path):
    readTestSettings("test_0.6/test_0.6.yaml")  # downloads data if missing
    dst = tmp_path / "configs" / "test_0.6"
    shutil.copytree(f"{get_test_data_path()}/test_0.6", dst)
    return dst / "test_0.6.yaml"


def _ui(tmp_path, deployment, **kw):
    ui = uiSettings.load(None, stateDir=str(tmp_path / "state"), **kw)
    ui["configs"] = [str(deployment)]
    return ui


def run(ui, coro):
    async def wrapper():
        app = uiApp.createApp(ui)
        async with TestClient(TestServer(app)) as client:
            return await coro(client, app)

    return asyncio.run(wrapper())


def test_settings(tmp_path):
    f = tmp_path / "ui.yaml"
    f.write_text("mode: slurm\nslurm:\n  partition: pq2\nconfigs: '*.yaml'\n")
    (tmp_path / "a.yaml").write_text("x: 1\n")
    (tmp_path / "a_vTEST.yaml").write_text("x: 1\n")
    s = uiSettings.load(str(f), port=9000)
    assert s["mode"] == "slurm" and s["port"] == 9000
    assert s["slurm"]["partition"] == "pq2" and s["slurm"]["cpusPerTask"] == 1
    assert list(uiSettings.findConfigs(s)) == ["a"]
    f.write_text("nonsense: 1\n")
    with pytest.raises(ValueError):
        uiSettings.load(str(f))


def test_pages(tmp_path, deployment):
    ui = _ui(tmp_path, deployment)
    status.scan(
        str(deployment),
        "20260110",
        store=status.StatusStore(f"{ui['stateDir']}/status.sqlite"),
    )

    async def check(client, app):
        r = await client.get("/")
        text = await r.text()
        assert r.status == 200 and "test_0.6" in text and "last scan" in text
        r = await client.get("/d/test_0.6?month=202601")
        text = await r.text()
        assert r.status == 200 and "2026-01-10" in text and "level1detect" in text
        r = await client.get("/d/test_0.6/day/20260110")
        text = await r.text()
        assert r.status == 200 and "level1detect_V1.2" in text
        r = await client.get("/d/test_0.6/config")
        text = await r.text()
        assert r.status == 200 and "leader_S1145792" in text and "valid" in text
        assert (await client.get("/d/nope")).status == 404
        assert (await client.get("/d/test_0.6/day/2026011")).status == 404
        r = await client.get("/d/test_0.6/ql/20260110/..%2F..%2Fetc/leader")
        assert r.status == 404
        r = await client.post(
            "/d/test_0.6/refresh",
            data={"case": "20260110"},
            headers={"Origin": "http://evil.example"},
        )
        assert r.status == 403
        r = await client.post("/d/test_0.6/refresh", data={"case": "x; rm -rf"})
        assert r.status == 400

    run(ui, check)


def test_refreshJob(tmp_path, deployment):
    ui = _ui(tmp_path, deployment)

    async def check(client, app):
        r = await client.post(
            "/d/test_0.6/refresh", data={"case": "20260110"}, allow_redirects=False
        )
        assert r.status == 303
        jobId = r.headers["Location"].split("/")[-1]
        for _ in range(120):
            job = app[uiApp.JOBS].get(jobId)
            if job["state"] in jobs.FINAL:
                break
            await asyncio.sleep(1)
        assert job["state"] == "done", app[uiApp.JOBS].tail(jobId)
        assert job["executor"] == "local"
        r = await client.get(f"/jobs/{jobId}")
        assert r.status == 200
        df = app[uiApp.STORE].read("test_0.6")
        assert set(df.day) == {"20260110"}

    run(ui, check)


def test_auth(tmp_path, deployment):
    ui = _ui(tmp_path, deployment, auth=True)
    auth.setPassword(ui["stateDir"], "secret")

    async def check(client, app):
        r = await client.get("/", allow_redirects=False)
        assert r.status == 303 and r.headers["Location"] == "/login"
        r = await client.post("/login", data={"password": "wrong"})
        assert "wrong password" in await r.text()
        r = await client.post(
            "/login", data={"password": "secret"}, allow_redirects=False
        )
        assert r.status == 303
        r = await client.get("/")
        assert r.status == 200 and "test_0.6" in await r.text()

    run(ui, check)


def test_localExecutor(tmp_path):
    ui = uiSettings.load(None, stateDir=str(tmp_path))
    jm = jobs.JobManager(ui)
    ok = jm.submit("ok", [sys.executable, "-c", "print('hello')"])
    bad = jm.submit("bad", [sys.executable, "-c", "raise SystemExit(3)"])
    slow = jm.submit("slow", [sys.executable, "-c", "import time; time.sleep(60)"])
    for _ in range(100):
        if (
            jm.get(ok["id"])["state"] in jobs.FINAL
            and jm.get(bad["id"])["state"] in jobs.FINAL
        ):
            break
        time.sleep(0.1)
    assert jm.get(ok["id"])["state"] == "done"
    assert "hello" in jm.tail(ok["id"])
    assert jm.get(bad["id"])["state"] == "failed"
    assert jm.get(slow["id"])["state"] == "running"
    assert jm.cancel(slow["id"])["state"] == "cancelled"
    with pytest.raises(KeyError):
        jm.get("../../etc/passwd")


def test_slurmExecutor(tmp_path):
    exe = executor.SlurmExecutor(partition="pq2", cpusPerTask=4, nice=10000)
    args = exe.sbatchArgs(["python", "-m", "VISSSlib", "x y"], "n", "l.log", "r.rc")
    assert args[:2] == ["sbatch", "--parsable"]
    assert "--partition=pq2" in args and "--nice=10000" in args
    assert args[-1] == "--wrap=python -m VISSSlib 'x y'; echo $? > r.rc"
    run_ = mock.Mock(return_value=mock.Mock(stdout="12345;cluster\n"))
    with mock.patch.object(executor.subprocess, "run", run_):
        assert exe.submit(["true"], "n", "l", str(tmp_path / "rc")) == "12345"
        run_.return_value = mock.Mock(stdout="PENDING\n")
        assert exe.state("12345", str(tmp_path / "rc")) == "queued"
        run_.return_value = mock.Mock(stdout="")
        assert exe.state("12345", str(tmp_path / "rc")) == "lost"
    (tmp_path / "rc").write_text("0\n")
    assert exe.state("12345", str(tmp_path / "rc")) == "done"


def test_executorFor():
    assert jobs.executorFor(["level1detect"], "slurm") == "slurm"
    assert jobs.executorFor(["metaRotation", "level1match"], "slurm") == "local"
    assert jobs.executorFor(["metaRotation"], "local") == "local"


def test_align(tmp_path, deployment):
    ui = _ui(tmp_path, deployment)

    async def check(client, app):
        r = await client.get("/d/test_0.6/align?day=20260110")
        text = await r.text()
        assert r.status == 200
        assert "value='20260110-083000'" in text and "Check alignment" in text
        r = await client.post(
            "/d/test_0.6/align",
            data={"leader": "20260110-083000", "follower": "20260110-999999"},
        )
        assert r.status == 400
        r = await client.post(
            "/d/test_0.6/align",
            data={
                "leader": "20260110-083000",
                "follower": "20260110-083000",
                "minSamples4rot": "10",
            },
            allow_redirects=False,
        )
        assert r.status == 303
        jobId = r.headers["Location"].split("/")[-1]
        for _ in range(600):
            job = app[uiApp.JOBS].get(jobId)
            if job["state"] in jobs.FINAL:
                break
            await asyncio.sleep(1)
        assert job["state"] == "done", app[uiApp.JOBS].tail(jobId)
        r = await client.get(f"/jobs/{jobId}")
        assert "Show result" in await r.text()
        r = await client.get(job["link"])
        text = await r.text()
        assert r.status == 200 and "move follower sideways" in text
        assert "camera_Ofz" in text
        r = await client.get(job["link"] + "/plot")
        assert r.status == 200 and r.content_type == "image/png"
        r = await client.get("/d/test_0.6/align?day=20260110")
        assert job["link"] in await r.text()

    run(ui, check)
