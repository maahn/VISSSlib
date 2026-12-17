import asyncio
import datetime
import json
import os
import shutil
import time
from unittest import mock

import pytest
import VISSSlib
from VISSSlib import reprocess, scheduler

from helpers import get_test_data_path, orderMtimes, readTestSettings

D = datetime.datetime


@pytest.fixture
def ui(tmp_path):
    readTestSettings("test_0.6/test_0.6.yaml")  # downloads data if missing
    dst = tmp_path / "configs" / "test_0.6"
    shutil.copytree(f"{get_test_data_path()}/test_0.6", dst)
    orderMtimes(VISSSlib.tools.readSettings(str(dst / "test_0.6.yaml")), "20260110")
    from VISSSlib.ui import settings as uiSettings

    s = uiSettings.load(None, stateDir=str(tmp_path / "state"))
    s["configs"] = [str(dst / "test_0.6.yaml")]
    return s


def _schedule(ui, **kw):
    s = scheduler.loadSchedule(ui)
    s.update(kw)
    scheduler.saveSchedule(ui, s)
    return s


def test_scheduleFile(ui):
    s = scheduler.loadSchedule(ui)
    assert s["dryRun"] is True and s["maxWorkers"] == 2
    _schedule(ui, lookback=10)
    _schedule(ui, lookback=12)
    assert scheduler.loadSchedule(ui)["lookback"] == 12
    assert len(os.listdir(os.path.join(ui["stateDir"], "backups"))) == 1
    for bad in [{"passTimes": ["25:00"]}, {"maxWorkers": -1}, {"foo": 1}]:
        with pytest.raises(ValueError):
            _schedule(ui, **bad)


def test_inWindow():
    s = {"window": {"start": "18:00", "end": "07:00", "days": ["fri"]}}
    assert scheduler.inWindow(s, D(2026, 11, 27, 19))  # friday evening
    assert scheduler.inWindow(s, D(2026, 11, 28, 6, 59))  # saturday morning
    assert not scheduler.inWindow(s, D(2026, 11, 28, 7))
    assert not scheduler.inWindow(s, D(2026, 11, 28, 19))  # saturday evening
    s = {"window": {"start": "08:00", "end": "17:00", "days": scheduler.WEEKDAYS}}
    assert scheduler.inWindow(s, D(2026, 11, 28, 12))
    assert not scheduler.inWindow(s, D(2026, 11, 28, 18))


def test_activeDeployments(ui):
    s = scheduler.loadSchedule(ui)
    assert scheduler.activeDeployments(ui, s) == {}  # ended, not live
    s["allow"] = ["test_0.6"]
    assert list(scheduler.activeDeployments(ui, s)) == ["test_0.6"]
    s["deployments"] = {"test_0.6": {"enabled": False}}
    assert scheduler.activeDeployments(ui, s) == {}


def test_passDryRun(ui, tmp_path):
    settings = ui["configs"][0]
    config = VISSSlib.tools.readSettings(settings)
    ff = VISSSlib.files.FindFiles("20260110", "leader", config)
    metaRot = ff.listFiles("metaRotation")[0]
    os.remove(metaRot)
    queue = str(tmp_path / "q")
    res = scheduler.runPass(
        settings, "20260110", queue, dryRun=True, resultFile=str(tmp_path / "r.json")
    )
    assert res["metaRotationPending"] == 1
    assert res["metaRotation"] == "would run (dry run)"
    assert reprocess.queueDepth(queue) == 0
    ff.clearCache()
    assert ff.listFiles("metaRotation") == []  # dry run: metaRotation not run
    assert json.load(open(tmp_path / "r.json"))["dryRun"] is True


def test_passQueuesWithoutDuplicates(ui, tmp_path):
    settings = ui["configs"][0]
    queue = str(tmp_path / "q")
    dp = mock.Mock()
    dp.generateAllCommands.return_value = [
        ("python -m VISSSlib tracking.trackParticles x", "/o/level1track_V1.2_x.nc"),
        ("python -m VISSSlib matching.createMetaRotation y", "/o/metaRotation_V.nc"),
    ]
    with (
        mock.patch.object(VISSSlib.products, "DataProductRange", return_value=[dp]),
        mock.patch.object(reprocess, "generateCommands", return_value={"leader": []}),
    ):
        res = scheduler.runPass(settings, "20260110", queue, dryRun=False)
        assert res["commands"] == 1 and res["perLevel"] == {"level1track": 1}
        assert reprocess.queueDepth(queue) == 1
        res = scheduler.runPass(settings, "20260110", queue, dryRun=False)
        assert res["commands"] == 0 and res["alreadyQueued"] == 1
        assert reprocess.queueDepth(queue) == 1


def test_tickDryRun(ui):
    _schedule(
        ui,
        allow=["test_0.6"],
        passTimes=["03:00"],
    )
    jobs = mock.Mock()
    jobs.list.return_value = []
    jobs.active.return_value = []
    queue = ui["queues"]["scheduled"]

    msgs = scheduler.tick(ui, now=D(2026, 11, 30, 3, 5), jobs=jobs)
    assert "pass 03:00: started for test_0.6 [dry run]" in msgs
    argv = jobs.submit.call_args[0][1]
    assert "--dry-run" in argv and jobs.submit.call_args[1]["executor"] == "local"
    jobs.submit.reset_mock()
    scheduler.tick(ui, now=D(2026, 11, 30, 3, 10), jobs=jobs)
    jobs.submit.assert_not_called()  # slot already done

    open(os.path.join(queue, "queue", "0--a.json"), "w").write("{}")
    msgs = scheduler.tick(ui, now=D(2026, 11, 30, 4, 0), jobs=jobs)
    assert any("would start 1" in m for m in msgs)
    jobs.submit.assert_not_called()

    msgs = scheduler.tick(ui, now=D(2026, 11, 30, 12, 0), jobs=jobs)
    assert "would create STOP (window end) [dry run]" in msgs
    assert not os.path.exists(scheduler.stopFile(queue))
    log = open(scheduler.schedulerLog(ui)).read()
    assert "tick 2026-11-30 12:00: outside window" in log


def test_tickStop(ui):
    _schedule(ui, dryRun=False, passTimes=[])
    queue = ui["queues"]["scheduled"]
    jobs = mock.Mock()
    jobs.list.return_value = []
    jobs.active.return_value = []
    scheduler.tick(ui, now=D(2026, 11, 30, 12, 0), jobs=jobs)
    assert os.path.exists(scheduler.stopFile(queue))
    scheduler.tick(ui, now=D(2026, 11, 30, 20, 0), jobs=jobs)
    assert not os.path.exists(scheduler.stopFile(queue))
    _schedule(ui, dryRun=False, passTimes=[], paused=True)
    scheduler.tick(ui, now=D(2026, 11, 30, 20, 5), jobs=jobs)
    assert os.path.exists(scheduler.stopFile(queue))


def test_workerHonoursStop(tmp_path):
    from functools import partial

    import taskqueue

    queue = str(tmp_path / "q")
    tq = taskqueue.TaskQueue(f"fq://{queue}")
    tq.insert([partial(VISSSlib.tools.runCommandInQueue, ("true", "/x/o.nc"))])
    open(os.path.join(queue, "STOP"), "w").write("x")
    VISSSlib.tools.worker1(queue, waitTime=0.1)  # returns at once
    assert reprocess.queueDepth(queue) == 1


def test_cron(ui, tmp_path):
    with pytest.raises(ValueError):
        scheduler.cronLines(ui)
    ui["_file"] = str(tmp_path / "ui.yaml")
    lines = scheduler.cronLines(ui)
    assert all(scheduler.CRON_TAG in l for l in lines)
    assert "scheduler.tick --ui-settings" in lines[0]
    assert "* umask 002; " in lines[0] and "(umask 002; nohup " in lines[1]
    assert "pgrep -f '^[^ ]*python[^ ]* -m VISSSlib ui --ui-settings" in lines[1]
    with (
        mock.patch.object(
            scheduler,
            "currentCron",
            return_value=["0 1 * * * other", "x # VISSS-UI old"],
        ),
        mock.patch.object(scheduler.subprocess, "run") as run,
    ):
        scheduler.installCron(ui)
    written = run.call_args[1]["input"].splitlines()
    assert written[0] == "0 1 * * * other" and len(written) == 3
    assert "x # VISSS-UI old" not in run.call_args[1]["input"]


def test_cronGroupAndWatchdog(ui, tmp_path):
    import subprocess

    ui["_file"] = str(tmp_path / "ui.yaml")
    ui["group"] = "ag_maahn"
    tick, watchdog = scheduler.cronLines(ui)
    assert " sg ag_maahn -c 'umask 002; " in tick
    assert "|| sg ag_maahn -c 'umask 002; nohup " in watchdog
    # run the watchdog's command the way cron does (sh -c) with a fake
    # python: it must not find itself and has to start the "UI"
    marker = tmp_path / "started"
    fake = tmp_path / "python"
    fake.write_text(f"#!/bin/sh\ntouch {marker}\n")
    fake.chmod(0o755)
    ui["python"] = str(fake)
    ui["group"] = None
    os.makedirs(ui["stateDir"], exist_ok=True)  # for ui.log
    cmd = scheduler.cronLines(ui)[1].split(" ", 5)[5]
    cmd = cmd.split(scheduler.CRON_TAG)[0]
    subprocess.run(["sh", "-c", cmd], check=True, timeout=30)
    for _ in range(50):
        if marker.exists():
            break
        time.sleep(0.1)
    assert marker.exists()
    for line in scheduler.cronLines(ui):
        assert subprocess.run(["sh", "-n", "-c", line.split(" ", 5)[5]]).returncode == 0


def test_schedulePage(ui):
    from aiohttp.test_utils import TestClient, TestServer
    from VISSSlib.ui import app as uiApp

    _schedule(ui, allow=["test_0.6"])

    async def check():
        app = uiApp.createApp(ui)
        async with TestClient(TestServer(app)) as client:
            r = await client.get("/schedule")
            text = await r.text()
            assert r.status == 200 and "dry run" in text and "test_0.6" in text
            r = await client.post("/schedule/yaml", data={"text": "maxWorkers: -3\n"})
            assert "Not saved" in await r.text()
            r = await client.post("/schedule/yaml", data={"text": "maxWorkers: 4\n"})
            assert scheduler.loadSchedule(ui)["maxWorkers"] == 4
            form = {
                "dryRun": "on",
                "passTimes": "18:00, 02:30",
                "lookback": "20",
                "passGraceHours": "6",
                "maxWorkers": "3",
                "checkEvery": "30",
                "startDelay": "10",
                "realtimeDays": "2",
                "windowStart": "19:00",
                "windowEnd": "06:00",
                "day": "mon",
                "dep:test_0.6": "on",
                "lookback:test_0.6": "7",
            }
            r = await client.post("/schedule", data=form)
            assert "Settings saved" in await r.text()
            s = scheduler.loadSchedule(ui)
            assert s["passTimes"] == ["18:00", "02:30"] and s["maxWorkers"] == 3
            assert s["window"] == {"start": "19:00", "end": "06:00", "days": ["mon"]}
            assert s["allow"] == ["test_0.6"] and s["paused"] is False
            assert s["deployments"] == {"test_0.6": {"lookback": 7}}
            r = await client.post("/schedule", data=dict(form, maxWorkers="x"))
            assert "Not saved" in await r.text()
            await client.post("/schedule/pause")
            assert scheduler.loadSchedule(ui)["paused"] is True
            r = await client.post("/schedule/tick")
            assert "paused" in await r.text()
            r = await client.post("/schedule/pass/test_0.6", allow_redirects=False)
            assert r.status == 303
            job = app[uiApp.JOBS].get(r.headers["Location"].split("/")[-1])
            assert "--dry-run" in job["argv"] and job["kind"] == "pass"
            r = await client.get("/queues")
            assert "Pause" in await r.text()

    asyncio.run(check())


def _syncState(path, finished, bytes=1e6, result="ok", running=False):
    with open(path, "w") as f:
        json.dump(
            {
                "running": running,
                "finished": finished,
                "result": result,
                "bytes": bytes,
                "currentPath": "/data/../../etc",
            },
            f,
        )


def test_tickSyncStates(ui):
    stateDir = os.path.join(ui["stateDir"], "syncstate")
    os.makedirs(stateDir)
    leader = os.path.join(stateDir, "leader_data@x.json")
    follower = os.path.join(stateDir, "follower_data@x.json")
    _schedule(
        ui,
        allow=["test_0.6"],
        passTimes=["03:00"],
        dryRun=False,
        syncStates={
            "test_0.6": [os.path.join(stateDir, "*_data@x.json")],
            "unknown_v1": [leader],
        },
    )
    jobs = mock.Mock()
    jobs.list.return_value = []
    jobs.active.return_value = []
    now = D(2026, 11, 30, 12, 0)

    # nothing there yet, failed run, run without data: no realtime steps
    scheduler.tick(ui, now=now, jobs=jobs)
    _syncState(leader, "2026-11-30T10:00:00+00:00", result="error")
    _syncState(follower, "2026-11-30T10:00:00+00:00", bytes=0)
    msgs = scheduler.tick(ui, now=now, jobs=jobs)
    assert not any(m.startswith("sync") for m in msgs)
    jobs.submit.assert_not_called()

    _syncState(leader, "2026-11-30T11:00:00+00:00")
    msgs = scheduler.tick(ui, now=now, jobs=jobs)
    assert "sync test_0.6 2026-11-30T11:00:00+00:00: started realtime steps" in msgs
    argv = jobs.submit.call_args[0][1]
    assert argv[3] == "products.processRealtime"
    assert argv[4].endswith("test_0.6.yaml") and argv[5:] == ["3", "--skip-existing"]
    assert not any("unknown_v1" in m for m in msgs)
    jobs.submit.reset_mock()

    # same run again: nothing; still running job: retried later
    assert not any(m.startswith("sync") for m in scheduler.tick(ui, now=now, jobs=jobs))
    _syncState(follower, "2026-11-30T11:10:00+00:00")
    jobs.active.return_value = [{"id": "x"}]
    msgs = scheduler.tick(ui, now=now, jobs=jobs)
    assert any("still running" in m for m in msgs)
    jobs.active.return_value = []
    msgs = scheduler.tick(ui, now=now, jobs=jobs)
    assert "sync test_0.6 2026-11-30T11:10:00+00:00: started realtime steps" in msgs

    # garbage and running syncs are ignored
    with open(leader, "w") as f:
        f.write("not json")
    _syncState(follower, "2026-11-30T12:00:00+00:00", running=True)
    jobs.submit.reset_mock()
    scheduler.tick(ui, now=now, jobs=jobs)
    jobs.submit.assert_not_called()


def test_validateSyncStates():
    s = dict(scheduler.SCHEDULE_DEFAULTS)
    s["syncStates"] = {"a_v1": ["relative.json"]}
    with pytest.raises(ValueError):
        scheduler.validateSchedule(s)
    s["syncStates"] = {"a_v1": ["/abs/*.json"]}
    scheduler.validateSchedule(s)


def test_tickStatusAfterJobs(ui):
    _schedule(ui, allow=["test_0.6"], passTimes=["03:00"], lookback=7)
    queue = ui["queues"]["scheduled"]
    settings = ui["configs"][0]
    jobs = mock.Mock()
    jobs.active.return_value = []

    def job(i, kind, state="done", argv=()):
        return dict(
            id=i, kind=kind, state=state, deployment="test_0.6", argv=list(argv)
        )

    old = job("0", "realtime")
    jobs.list.return_value = [old]
    now = D(2026, 1, 10, 12, 0)  # outside the worker window

    def statusCalls(msgs):
        return [m for m in msgs if m.startswith("status")]

    # first tick: jobs that ended before are not scanned
    assert statusCalls(scheduler.tick(ui, now=now, jobs=jobs)) == []

    # finished realtime run: scanned at the next tick, once
    jobs.list.return_value = [job("1", "realtime"), old]
    msgs = scheduler.tick(ui, now=now, jobs=jobs)
    assert statusCalls(msgs) == ["status test_0.6: scanning 20260108-20260110"]
    argv = jobs.submit.call_args[0][1]
    assert argv[3:6] == ["status", settings, "20260108-20260110"]
    assert argv[6:] == ["--db", ui["statusDb"]]
    assert jobs.submit.call_args[1]["kind"] == "status"
    jobs.submit.reset_mock()
    assert statusCalls(scheduler.tick(ui, now=now, jobs=jobs)) == []

    # running and dry run jobs: no scan
    jobs.list.return_value = [
        job("3", "pass", argv=["--dry-run"]),
        job("2", "pass", state="running"),
        job("1", "realtime"),
    ]
    assert statusCalls(scheduler.tick(ui, now=now, jobs=jobs)) == []

    # finished pass: waits while the queue has tasks inside the window
    jobs.list.return_value[1] = job("2", "pass")
    open(os.path.join(queue, "queue", "0--a.json"), "w").write("{}")
    inWin = D(2026, 1, 10, 20, 0)
    assert statusCalls(scheduler.tick(ui, now=inWin, jobs=jobs)) == []
    # a status scan already running: waits as well
    os.remove(os.path.join(queue, "queue", "0--a.json"))
    jobs.active.return_value = [dict(id="s", kind="status")]
    assert statusCalls(scheduler.tick(ui, now=inWin, jobs=jobs)) == []
    jobs.active.return_value = []
    msgs = scheduler.tick(ui, now=inWin, jobs=jobs)
    assert statusCalls(msgs) == ["status test_0.6: scanning 20260104-20260110"]
    assert statusCalls(scheduler.tick(ui, now=inWin, jobs=jobs)) == []

    # a pass whose queue is not drained: scanned when the window closes
    jobs.list.return_value.insert(0, job("4", "pass"))
    open(os.path.join(queue, "queue", "0--a.json"), "w").write("{}")
    assert statusCalls(scheduler.tick(ui, now=inWin, jobs=jobs)) == []
    msgs = scheduler.tick(ui, now=D(2026, 1, 11, 8, 0), jobs=jobs)
    assert statusCalls(msgs) == ["status test_0.6: scanning 20260104-20260110"]
    os.remove(os.path.join(queue, "queue", "0--a.json"))

    # finished reprocess job of the UI: its days, clipped to the deployment
    rp = ["py", "-m", "VISSSlib", "reprocess", settings, "20251115-20251122"]
    jobs.list.return_value.insert(0, job("5", "reprocess", argv=rp))
    msgs = scheduler.tick(ui, now=now, jobs=jobs)
    assert statusCalls(msgs) == ["status test_0.6: scanning 20251120-20251122"]
    jobs.list.return_value.insert(0, job("6", "reprocess", argv=rp + ["--dry-run"]))
    assert statusCalls(scheduler.tick(ui, now=now, jobs=jobs)) == []

    # tasks queued by hand: scanned once the queue is drained, not when the
    # window closes without having been open
    def task(day):
        cmd = (
            f"export OMP_NUM_THREADS=1; /venv/bin/python -m VISSSlib "
            f"matching.matchParticles {settings} /data/level1detect/"
            f"level1detect_V1.2_x_S1242799_{day}-194000.nc --skip-existing"
        )
        out = f"/data/level1match_V1.2_x_S1242799_{day}-194000.nc"
        return {"payload": [["VISSSlib.tools", "runCommandInQueue"], [[cmd, out]]]}

    for i, day in enumerate(["20251212", "20251210", "20251211"]):
        with open(os.path.join(queue, "queue", f"0--t{i}.json"), "w") as f:
            json.dump(task(day), f)
    assert statusCalls(scheduler.tick(ui, now=now, jobs=jobs)) == []
    assert statusCalls(scheduler.tick(ui, now=D(2026, 1, 11, 8), jobs=jobs)) == []
    for i in range(3):
        os.remove(os.path.join(queue, "queue", f"0--t{i}.json"))
    msgs = scheduler.tick(ui, now=now, jobs=jobs)
    assert statusCalls(msgs) == ["status test_0.6: scanning 20251210-20251212"]
