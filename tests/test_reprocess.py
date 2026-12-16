import os
import shutil
from unittest import mock

import pytest
import VISSSlib
from VISSSlib import reprocess

from helpers import get_test_data_path, orderMtimes, readTestSettings


@pytest.fixture
def deployment(tmp_path):
    readTestSettings("test_0.6/test_0.6.yaml")  # downloads data if missing
    dst = tmp_path / "test_0.6"
    shutil.copytree(f"{get_test_data_path()}/test_0.6", dst)
    settings = str(dst / "test_0.6.yaml")
    orderMtimes(VISSSlib.tools.readSettings(settings), "20260110")
    return settings


def test_reprocessForced(deployment, tmp_path):
    queue = str(tmp_path / "queue")
    config = VISSSlib.tools.readSettings(deployment)
    ff = VISSSlib.files.FindFiles("20260110", "leader", config)
    before = os.path.getmtime(ff.listFiles("level1track")[0])

    dry = reprocess.reprocess(
        deployment,
        "20260110",
        ["level1track"],
        queue,
        reprocess.LocalWorkers(queue, nJobs=1),
        skipExisting=False,
        dryRun=True,
    )
    assert dry["level1track"] == 1
    assert reprocess.queueDepth(queue) == 0

    workers = reprocess.LocalWorkers(queue, nJobs=1)
    res = reprocess.reprocess(
        deployment,
        "20260110",
        ["level1track"],
        queue,
        workers,
        nWorkers=1,
        skipExisting=False,
        pollSeconds=1,
    )
    for p in workers.procs:
        p.terminate()
    assert res == {"level1track": 1, "passes": 0, "broken": {"level1track": 0}}
    assert os.path.getmtime(ff.listFiles("level1track")[0]) > before
    assert ff.listBroken("level1track") == []
    assert reprocess.queueDepth(queue) == 0


def test_reprocessRetryBroken(deployment, tmp_path):
    queue = str(tmp_path / "queue")
    config = VISSSlib.tools.readSettings(deployment)
    ff = VISSSlib.files.FindFiles("20260110", "leader", config)
    fTrack = ff.listFiles("level1track")[0]
    os.remove(fTrack)
    with open(fTrack + ".broken.txt", "w") as f:
        f.write("command\nTraceback\nValueError: test failure\n")

    # without retryBroken the sentinel counts as done
    dry = reprocess.reprocess(
        deployment,
        "20260110",
        ["level1track"],
        queue,
        reprocess.LocalWorkers(queue, nJobs=1),
        dryRun=True,
    )
    assert dry["level1track"] == 0
    # a dry run with retryBroken does not delete it
    reprocess.reprocess(
        deployment,
        "20260110",
        ["level1track"],
        queue,
        reprocess.LocalWorkers(queue, nJobs=1),
        dryRun=True,
        retryBroken=True,
    )
    assert os.path.exists(fTrack + ".broken.txt")

    workers = reprocess.LocalWorkers(queue, nJobs=1)
    res = reprocess.reprocess(
        deployment,
        "20260110",
        ["level1track"],
        queue,
        workers,
        nWorkers=1,
        pollSeconds=1,
        retryBroken=True,
    )
    for p in workers.procs:
        p.terminate()
    assert res["level1track"] == 1
    assert res["broken"] == {"level1track": 0}
    assert os.path.exists(fTrack)
    assert not os.path.exists(fTrack + ".broken.txt")


def test_metaRotationSerial(tmp_path):
    """metaRotation is run in this process, never queued."""
    queue = str(tmp_path / "queue")
    workers = mock.Mock()
    with (
        mock.patch.object(
            reprocess, "generateCommands", return_value={"leader": ["cmd"]}
        ),
        mock.patch.object(
            VISSSlib.matching, "createMetaRotation"
        ) as createMetaRotation,
    ):
        n = reprocess.processLevel(
            "metaRotation", "s.yaml", "20260110", queue, workers, 2
        )
    assert n == 1
    createMetaRotation.assert_called_once_with("20260110", "s.yaml", skipExisting=True)
    workers.start.assert_not_called()
    assert reprocess.queueDepth(queue) == 0


def test_slurmWorkerName(tmp_path):
    w = reprocess.SlurmWorkers(str(tmp_path / "q_EXPRESS"), partition="pq2")
    assert reprocess.workerJobName(w.queue) == "visss-worker-q_EXPRESS"
    with mock.patch.object(reprocess.subprocess, "run") as run:
        run.return_value = mock.Mock(stdout="1\n2\n")
        assert w.count() == 2
        assert "visss-worker-q_EXPRESS" in run.call_args[0][0]
    with mock.patch.object(w.executor, "submit", return_value="7") as submit:
        w.start(2)
    assert submit.call_count == 2
    argv, name = submit.call_args[0][:2]
    assert name == "visss-worker-q_EXPRESS"
    assert argv[2:] == ["VISSSlib", "worker", w.queue, "--n-jobs", "1"]
    assert submit.call_args[1]["cwd"] == reprocess.processingDir(w.queue)


def _writeTask(queue, leaseEnd, ident, fOut, mtime):
    import json

    os.makedirs(os.path.join(queue, "queue"), exist_ok=True)
    os.makedirs(os.path.join(queue, "movement"), exist_ok=True)
    name = f"{leaseEnd}--{ident}.json"
    path = os.path.join(queue, "queue", name)
    task = {
        "payload": [
            ["VISSSlib.tools", "runCommandInQueue"],
            [["true", fOut]],
            {},
            -1,
        ],
        "id": ident,
    }
    with open(path, "w") as f:
        json.dump(task, f)
    with open(os.path.join(queue, "movement", ident), "w") as f:
        f.write(name + "\n")
    os.utime(path, (mtime, mtime))
    return path


def test_removeFinishedLeased(tmp_path):
    """A finished task left under its lease is removed, others stay."""
    import time

    queue = str(tmp_path / "queue")
    now = time.time()
    leased = int(now) + 3600
    done = tmp_path / "done"
    done.mkdir()

    # finished: output newer than the task file -> removed
    out1 = str(done / "a")
    open(out1, "w").close()
    t1 = _writeTask(queue, leased, "aaa", out1, now - 100)
    # output older than the enqueue time (earlier run) -> kept
    out2 = str(done / "b")
    open(out2, "w").close()
    os.utime(out2, (now - 1000, now - 1000))
    t2 = _writeTask(queue, leased, "bbb", out2, now - 100)
    # broken sentinel counts as finished -> removed
    out3 = str(done / "c")
    open(out3 + ".broken.txt", "w").close()
    t3 = _writeTask(queue, leased, "ccc", out3, now - 100)
    # not leased (lease in the past) -> kept, a worker takes it
    out4 = str(done / "d")
    open(out4, "w").close()
    t4 = _writeTask(queue, int(now) - 10, "ddd", out4, now - 100)
    # no output at all -> kept
    t5 = _writeTask(queue, leased, "eee", str(done / "e"), now - 100)

    assert reprocess.removeFinishedLeased(queue) == 2
    assert not os.path.exists(t1) and not os.path.exists(t3)
    assert not os.path.exists(os.path.join(queue, "movement", "aaa"))
    assert all(os.path.exists(t) for t in (t2, t4, t5))
    assert reprocess.queueDepth(queue) == 3


def test_waitForDrainStaleLease(tmp_path):
    """waitForDrain does not wait for the lease of a finished task."""
    import time

    queue = str(tmp_path / "queue")
    out = str(tmp_path / "done")
    open(out, "w").close()
    _writeTask(queue, int(time.time()) + 6 * 3600, "aaa", out, time.time() - 100)
    workers = mock.Mock()
    workers.count.return_value = 1
    with mock.patch.object(reprocess.time, "sleep"):
        reprocess.waitForDrain("test", queue, workers, 1, pollSeconds=0)
    assert reprocess.queueDepth(queue) == 0
