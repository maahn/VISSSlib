import asyncio
import datetime
import json
import os
import shutil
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
        spoolDir=os.path.join(ui["stateDir"], "spool"),
    )
    os.makedirs(os.path.join(ui["stateDir"], "spool"))
    jobs = mock.Mock()
    jobs.active.return_value = []
    queue = ui["queues"]["scheduled"]

    msgs = scheduler.tick(ui, now=D(2026, 11, 30, 3, 5), jobs=jobs)
    assert "pass 03:00: started for test_0.6 [dry run]" in msgs
    argv = jobs.submit.call_args[0][1]
    assert "--dry-run" in argv and jobs.submit.call_args[1]["executor"] == "local"
    jobs.submit.reset_mock()
    scheduler.tick(ui, now=D(2026, 11, 30, 3, 10), jobs=jobs)
    jobs.submit.assert_not_called()  # slot already done

    with open(os.path.join(ui["stateDir"], "spool", "test_0.6.transfer"), "w") as f:
        f.write("test_0.6.yaml 20260110 ../../etc/passwd\n")
    with open(os.path.join(ui["stateDir"], "spool", "evil.transfer"), "w") as f:
        f.write("x\n")
    open(os.path.join(queue, "queue", "0--a.json"), "w").write("{}")
    msgs = scheduler.tick(ui, now=D(2026, 11, 30, 4, 0), jobs=jobs)
    assert "transfer test_0.6 ['20260110']: would run realtime steps [dry run]" in msgs
    assert not any("evil" in m for m in msgs)
    assert any("would start 1" in m for m in msgs)
    jobs.submit.assert_not_called()
    msgs = scheduler.tick(ui, now=D(2026, 11, 30, 4, 5), jobs=jobs)
    assert not any("transfer" in m for m in msgs)

    msgs = scheduler.tick(ui, now=D(2026, 11, 30, 12, 0), jobs=jobs)
    assert "would create STOP (window end) [dry run]" in msgs
    assert not os.path.exists(scheduler.stopFile(queue))
    log = open(scheduler.schedulerLog(ui)).read()
    assert "tick 2026-11-30 12:00: outside window" in log


def test_tickStop(ui):
    _schedule(ui, dryRun=False, passTimes=[])
    queue = ui["queues"]["scheduled"]
    jobs = mock.Mock()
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
    assert "old" not in run.call_args[1]["input"]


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
                "spoolDir": "",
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
