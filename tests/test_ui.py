import asyncio
import os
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
    assert s["statusDb"] == os.path.join(s["stateDir"], "status.sqlite")
    s = uiSettings.load(str(f), stateDir="state", statusDb="db/status.sqlite")
    assert s["stateDir"] == str(tmp_path / "state")
    assert s["statusDb"] == str(tmp_path / "db" / "status.sqlite")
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
        assert r.status == 200 and "test_0.6" in text and "Last scan" in text
        r = await client.get("/d/test_0.6")
        text = await r.text()
        assert r.status == 200 and "data-day='20260110'" in text
        assert "level1detect" in text
        # whole deployment (2025-11-20 ... 2026-01-12), newest first
        assert "id='m202511'" in text and "id='m202601'" in text
        assert text.index("data-day='20260112'") < text.index("data-day='20251120'")
        assert "data-day='20251119'" not in text and "data-day='20260113'" not in text
        assert "s-complete" in text and "?month=" not in text
        # old month links jump to the month
        r = await client.get("/d/test_0.6?month=202512", allow_redirects=False)
        assert r.status == 302 and r.headers["Location"] == "/d/test_0.6#m202512"
        assert (await client.get("/d/test_0.6?month=x")).status == 400
        r = await client.get("/d/test_0.6/day/20260110")
        text = await r.text()
        assert r.status == 200 and "level1detect_V1.2" in text
        assert "Raw data (level0)" in text and "frames/h" in text
        # quicklooks are grouped by product, not by camera
        qls = text[text.index("<h2>Quicklooks</h2>") :]
        levels = [lv for lv in ["level0", "level1detect", "level2detect"]]
        pos = [qls.find(f"<h3>{lv}</h3>") for lv in levels if f"<h3>{lv}</h3>" in qls]
        assert pos == sorted(pos)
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


def test_overviewOrder():
    from addict import Dict

    entries = [
        ("old", Dict(end="2022-01-31")),
        ("broken", None),
        ("live_b", Dict(end="today")),
        ("new", Dict(end="2025-05-01")),
        ("live_a", Dict(end="today")),
    ]
    order = [n for n, _ in uiApp.overviewOrder(entries)]
    assert order == ["live_a", "live_b", "broken", "new", "old"]


def test_hideDeployment(tmp_path, deployment):
    ui = _ui(tmp_path, deployment)

    async def check(client, app):
        text = await (await client.get("/")).text()
        assert "action='/d/test_0.6/hide'" in text and "Hidden deployments" not in text
        r = await client.post("/d/test_0.6/hide", allow_redirects=False)
        assert r.status == 303 and uiApp.loadHidden(ui) == {"test_0.6"}
        text = await (await client.get("/")).text()
        assert "Hidden deployments (1)" in text
        assert "action='/d/test_0.6/show'" in text
        assert "No deployments found" not in text
        # still reachable
        assert (await client.get("/d/test_0.6")).status == 200
        await client.post("/d/test_0.6/show", allow_redirects=False)
        assert uiApp.loadHidden(ui) == set()
        assert (await client.post("/d/nope/hide")).status == 404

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
        # after 5 failures the address is blocked, even with the right password
        for _ in range(5):
            await client.post("/login", data={"password": "wrong"})
        r = await client.post("/login", data={"password": "secret"})
        assert "too many failed logins" in await r.text()

    run(ui, check)


def test_loginThrottle():
    t = auth.LoginThrottle(maxFailures=3, window=60)
    for i in range(3):
        assert not t.blocked("a", now=100 + i)
        t.fail("a", now=100 + i)
    assert t.blocked("a", now=103)
    assert not t.blocked("b", now=103)
    # failures leave the window
    assert not t.blocked("a", now=161)
    t.fail("a", now=200)
    t.reset("a")
    assert not t.blocked("a", now=201)


def test_sslSettings(tmp_path):
    f = tmp_path / "ui.yaml"
    f.write_text("sslCert: cert.pem\nsslKey: key.pem\n")
    ui = uiSettings.load(str(f))
    assert ui["sslCert"] == str(tmp_path / "cert.pem")
    assert ui["sslKey"] == str(tmp_path / "key.pem")
    f.write_text("sslCert: cert.pem\n")
    with pytest.raises(ValueError):
        uiSettings.load(str(f))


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
    assert args[-1] == "--wrap=umask 002; python -m VISSSlib 'x y'; echo $? > r.rc"
    args = executor.SlurmExecutor(umask="").sbatchArgs(["true"], "n", "l", "r.rc")
    assert args[-1] == "--wrap=true; echo $? > r.rc"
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


def test_reprocessFromUI(tmp_path, deployment):
    import os

    import VISSSlib
    from helpers import orderMtimes

    config = VISSSlib.tools.readSettings(str(deployment))
    orderMtimes(config, "20260110")
    ff = VISSSlib.files.FindFiles("20260110", "leader", config)
    before = os.path.getmtime(ff.listFiles("level1track")[0])
    ui = _ui(tmp_path, deployment, workers=1, localJobs=1)

    async def check(client, app):
        r = await client.get("/d/test_0.6/day/20260110")
        text = await r.text()
        assert "Redraw quicklooks" in text
        assert "levels=level1match&amp;withChildren=1" in text
        assert "levels=level1match'" in text
        r = await client.get("/d/test_0.6/reprocess?start=20260110&levels=level2track")
        text = await r.text()
        assert "value='level2track' checked" in text
        assert "name='withChildren'>" in text
        assert "name='start' value='20260110'" in text
        assert "name='end' value='20260110'" in text
        # without dates the form covers the whole deployment (YAML start/end)
        text = await (await client.get("/d/test_0.6/reprocess")).text()
        assert "name='start' value='20251120'" in text
        assert "name='end' value='20260112'" in text
        r = await client.get(
            "/d/test_0.6/reprocess?start=20260110&levels=level2track"
            "&withChildren=1&retryBroken=1"
        )
        text = await r.text()
        assert "name='withChildren' checked" in text
        assert "name='retryBroken' checked" in text
        r = await client.post(
            "/d/test_0.6/reprocess",
            data={
                "start": "20260110",
                "levels": "level1track",
                "withChildren": "on",
                "retryBroken": "on",
                "dryRun": "on",
            },
            allow_redirects=False,
        )
        assert r.status == 303
        job = app[uiApp.JOBS].get(r.headers["Location"].split("/")[-1])
        lv = job["argv"][job["argv"].index("--levels") + 1].split(",")
        assert lv[0] == "level1track" and "level2track" in lv and "allDone" in lv
        assert "level1match" not in lv and "level2match" not in lv
        assert "--retry-broken" in job["argv"]
        for _ in range(300):
            if app[uiApp.JOBS].get(job["id"])["state"] in jobs.FINAL:
                break
            await asyncio.sleep(1)
        assert "value='level1track'>" in text
        assert "metaRotation · local, serial" in text
        r = await client.post(
            "/d/test_0.6/reprocess", data={"start": "2026011", "levels": "x"}
        )
        assert r.status == 400
        r = await client.post(
            "/d/test_0.6/reprocess",
            data={"start": "20260110", "levels": "level1track", "force": "on"},
            allow_redirects=False,
        )
        assert r.status == 303
        jobId = r.headers["Location"].split("/")[-1]
        job = app[uiApp.JOBS].get(jobId)
        assert job["executor"] == "local"
        assert "--force" in job["argv"] and "--executor" in job["argv"]
        for _ in range(300):
            job = app[uiApp.JOBS].get(jobId)
            if job["state"] in jobs.FINAL:
                break
            await asyncio.sleep(1)
        assert job["state"] == "done", app[uiApp.JOBS].tail(jobId)
        assert os.path.getmtime(ff.listFiles("level1track")[0]) > before
        r = await client.get("/queues")
        assert r.status == 200 and "reprocess" in await r.text()

    run(ui, check)


def test_queueLeftovers(tmp_path):
    import json
    import os

    from VISSSlib import reprocess

    ui = uiSettings.load(None, stateDir=str(tmp_path / "state"))
    queue = ui["queues"]["reprocess"]
    os.makedirs(f"{queue}/queue")
    out = tmp_path / "out.nc"
    out.write_text("x")
    future = int(time.time()) + 3600
    for i, (ts, o) in enumerate(
        [(future, out), (future, tmp_path / "missing.nc"), (0, out)]
    ):
        payload = {
            "payload": [
                ["VISSSlib.tools", "runCommandInQueue"],
                [["cmd", str(o)]],
                {},
                -1,
            ],
            "id": f"id{i}",
        }
        with open(f"{queue}/queue/{ts}--id{i}.json", "w") as f:
            json.dump(payload, f)
    stuck = reprocess.stuckTasks(queue)
    assert [os.path.basename(t["file"]) for t in stuck] == [f"{future}--id0.json"]
    with pytest.raises(ValueError):
        reprocess.deleteTasks(queue, [str(out)])

    async def check(client, app):
        r = await client.get("/queues")
        assert "1 leftover entries" in await r.text()
        r = await client.post("/queues/reprocess/stuck", allow_redirects=False)
        assert r.status == 303
        assert reprocess.queueDepth(queue) == 2
        assert reprocess.stuckTasks(queue) == []
        assert (await client.post("/queues/nope/stuck")).status == 404

    run(ui, check)


def test_localWorkerCount(tmp_path):
    from VISSSlib import reprocess

    import taskqueue
    from functools import partial

    import VISSSlib

    ui = uiSettings.load(None, stateDir=str(tmp_path / "state"), localJobs=2)
    queue = ui["queues"]["reprocess"]
    # a task that keeps the worker busy; an idle worker exits at once
    taskqueue.TaskQueue(f"fq://{queue}").insert(
        [partial(VISSSlib.tools.runCommandInQueue, ("sleep 20", str(tmp_path / "o")))]
    )

    async def check(client, app):
        r = await client.post(
            "/queues/reprocess/workers", data={"n": "1"}, allow_redirects=False
        )
        assert r.status == 303
        for _ in range(50):
            if reprocess.localWorkerPids(queue):
                break
            await asyncio.sleep(0.2)
        await asyncio.sleep(2)  # forked worker processes must not count
        assert len(reprocess.localWorkerPids(queue)) == 1
        for j in app[uiApp.JOBS].active(kind="worker"):
            app[uiApp.JOBS].cancel(j["id"])

    run(ui, check)


def test_configEditor(tmp_path, deployment):
    import hashlib
    import os
    import subprocess

    repo = deployment.parent
    for args in [
        ["init", "-q"],
        ["config", "user.email", "test@example.org"],
        ["config", "user.name", "test"],
        ["add", "test_0.6.yaml"],
        ["commit", "-q", "-m", "init"],
    ]:
        subprocess.run(["git", "-C", str(repo)] + args, check=True)
    ui = _ui(tmp_path, deployment)
    original = deployment.read_text()
    base = hashlib.sha256(original.encode()).hexdigest()

    async def check(client, app):
        r = await client.get("/d/test_0.6/config/settings")
        assert "leader_S1145792" in await r.text()
        assert (await client.get("/d/test_0.6/config/other")).status == 404

        r = await client.post(
            "/d/test_0.6/config/settings",
            data={"text": "a: [", "base": base, "action": "check"},
        )
        text = await r.text()
        assert "not valid YAML" in text and "value='save'" not in text

        new = original.rstrip("\n") + "\n# checked in the UI\n"
        r = await client.post(
            "/d/test_0.6/config/settings",
            data={"text": new, "base": base, "action": "check"},
        )
        text = await r.text()
        assert "+# checked in the UI" in text and "value='save'" in text

        r = await client.post(
            "/d/test_0.6/config/settings",
            data={"text": new, "base": "0" * 64, "action": "save", "message": "x"},
        )
        assert "changed since you opened it" in await r.text()
        assert deployment.read_text() == original

        r = await client.post(
            "/d/test_0.6/config/settings",
            data={"text": new, "base": base, "action": "save", "message": "note"},
            allow_redirects=False,
        )
        assert r.status == 303 and "committed" in r.headers["Location"]
        assert deployment.read_text() == new

        ki = repo / "test_0.6.knownIssues.yaml"
        empty = hashlib.sha256(b"").hexdigest()
        r = await client.post(
            "/d/test_0.6/config/knownIssues",
            data={"text": "- days: 2026\n", "base": empty, "action": "save"},
        )
        assert "YYYYMMDD" in await r.text() and not ki.exists()
        r = await client.post(
            "/d/test_0.6/config/knownIssues",
            data={
                "text": "- days: 20260110\n  reason: test\n",
                "base": empty,
                "action": "save",
                "message": "accept",
            },
            allow_redirects=False,
        )
        assert r.status == 303 and ki.exists()

    run(ui, check)
    log = subprocess.run(
        ["git", "-C", str(repo), "log", "--format=%s"], capture_output=True, text=True
    ).stdout.split()
    assert log[:2] == ["accept", "note"]
    leftovers = [f for f in os.listdir(repo) if ".tmp" in f or ".check." in f]
    assert leftovers == []


def test_manyJobs(tmp_path):
    import json
    import os

    ui = uiSettings.load(None, stateDir=str(tmp_path))
    jm = jobs.JobManager(ui)
    slow = jm.submit("slow", [sys.executable, "-c", "import time; time.sleep(30)"])
    # 300 newer finished jobs, and 300 old ones
    for i, day in enumerate(["20990101"] * 300 + ["20000101"] * 300):
        jid = f"{day}-{i // 60:02d}{i % 60:02d}00-{i:06x}"
        rec = dict(
            id=jid,
            name="x",
            deployment=None,
            kind="worker",
            argv=["x"],
            executor="local",
            log=str(tmp_path / f"jobs/{jid}.log"),
            rc=str(tmp_path / f"jobs/{jid}.rc"),
            created="x",
            state="done",
            handle="1",
            link=None,
        )
        with open(tmp_path / f"jobs/{jid}.json", "w") as f:
            json.dump(rec, f)
    assert [j["id"] for j in jm.active()] == [slow["id"]]  # not in the newest 100
    assert len(jm.list()) == 100
    assert jm.prune(keepDays=60, keepMin=200) == 300
    assert len(os.listdir(tmp_path / "jobs")) == 300 + 2  # + slow .json/.log
    assert jm.get(slow["id"])["state"] == "running"
    jm.cancel(slow["id"])


def test_schedulerLogRotation(tmp_path):
    from VISSSlib import scheduler

    ui = uiSettings.load(None, stateDir=str(tmp_path))
    scheduler.appendLog(ui, ["a" * 100] * 20, maxBytes=1000)
    scheduler.appendLog(ui, ["new line"], maxBytes=1000)
    assert (tmp_path / "scheduler.log.1").exists()
    assert scheduler.tailLog(ui) == "new line\n"
    scheduler.appendLog(ui, [f"line {i}" for i in range(5000)], maxBytes=10**9)
    tail = scheduler.tailLog(ui, nBytes=100)
    assert tail.endswith("line 4999\n") and tail.startswith("line ")


def test_shareQueue(tmp_path, deployment):
    from VISSSlib.ui import process

    def job(name, case, id="j1"):
        argv = ["py", "-m", "VISSSlib", "reprocess", "s.yaml", case, "--levels", "x"]
        return dict(id=id, name=f"reprocess {name} {case}", deployment=name, argv=argv)

    assert process._jobDays(job("a", "20260101-20260110")) == ("20260101", "20260110")
    assert process._jobDays(job("a", "20260105")) == ("20260105", "20260105")
    assert process._jobDays(dict(argv=["x"])) is None
    running = [job("test_0.6", "20251201-20251231"), job("other", "20260110")]
    sc = process._sharingConflicts
    assert sc(running, "test_0.6", "20260101", "20260112") == []
    assert sc(running, "test_0.6", "20251231", "20260105") == running[:1]
    assert sc(running, "other2", "20250101", "20270101") == []
    assert sc([dict(deployment="test_0.6", argv=[])], "test_0.6", "1", "2") != []

    ui = _ui(tmp_path, deployment)
    busy = [job("test_0.6", "20260110", id="busyjob")]

    async def check(client, app):
        text = await (await client.get("/d/test_0.6/reprocess")).text()
        assert "name='shareQueue'" not in text
        with mock.patch.object(process, "_activeOnQueue", return_value=busy):
            text = await (await client.get("/d/test_0.6/reprocess")).text()
            assert "already using the queue" in text and "name='shareQueue'" in text
            form = {"start": "20260109", "end": "20260110", "levels": "level2detect"}
            r = await client.post(
                "/d/test_0.6/reprocess", data=form, allow_redirects=False
            )
            assert r.status == 303 and r.headers["Location"] == "/jobs/busyjob"
            form["shareQueue"] = "on"
            r = await client.post(
                "/d/test_0.6/reprocess", data=form, allow_redirects=False
            )
            assert r.status == 200 and "Cannot share the queue" in await r.text()
            form.update(start="20260111", end="20260112", dryRun="on")
            r = await client.post(
                "/d/test_0.6/reprocess", data=form, allow_redirects=False
            )
            assert r.status == 303 and r.headers["Location"] != "/jobs/busyjob"

    run(ui, check)
