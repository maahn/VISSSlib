import os
import shutil

import pytest
import VISSSlib
from VISSSlib import status

from helpers import get_test_data_path, orderMtimes, readTestSettings


def test_classify():
    c = status.classify
    assert c(1, 0, 0, 0, True) == "complete"
    assert c(1, 0, 0, 0, False) == "outdated"
    assert c(1, 0, 1, 0, True) == "broken"
    assert c(1, 0, 0, 2, True) == "partial"
    assert c(0, 0, 0, 1, True) == "missing"
    assert c(0, 0, 0, 1, True, waiting=True) == "waiting"
    assert c(0, 2, 0, 0, True) == "nodata"
    assert c(0, 0, 0, 0, True) == "noinput"
    assert c(0, 0, 1, 0, True, accepted="snow") == "accepted"
    assert c(1, 0, 0, 0, True, accepted="snow") == "complete"


@pytest.fixture
def deployment(tmp_path):
    readTestSettings("test_0.6/test_0.6.yaml")  # downloads data if missing
    dst = tmp_path / "test_0.6"
    shutil.copytree(f"{get_test_data_path()}/test_0.6", dst)
    orderMtimes(VISSSlib.tools.readSettings(str(dst / "test_0.6.yaml")), "20260110")
    return dst


def test_scan(deployment):
    settings = str(deployment / "test_0.6.yaml")
    config = VISSSlib.tools.readSettings(settings)
    ffL = VISSSlib.files.FindFiles("20260110", "leader", config)
    os.remove(ffL.listFiles("level1track")[0])
    fMatch = ffL.listFiles("level1match")[0]
    with open(fMatch + ".broken.txt", "w") as f:
        f.write("command\nTraceback\nValueError: test failure\n")
    with open(deployment / "test_0.6.knownIssues.yaml", "w") as f:
        f.write("- days: 20260110\n  levels: [level2match]\n  reason: tested\n")

    store = status.StatusStore(str(deployment / "status.sqlite"))
    df = status.scan(settings, "20260109-20260110", store=store)
    st = df.set_index(["day", "level", "camera"]).state

    assert st["20260109", "level1detect", "leader"] == "noinput"
    assert st["20260110", "level1detect", "leader"] == "complete"
    assert st["20260110", "level1detect", "follower"] == "complete"
    assert st["20260110", "level2detect", "leader"] == "complete"
    assert st["20260110", "level1track", "leader"] == "missing"
    assert st["20260110", "level1match", "leader"] == "broken"
    assert st["20260110", "level2match", "leader"] == "accepted"
    row = df[(df.day == "20260110") & (df.level == "level1match")].iloc[0]
    assert "ValueError: test failure" in row.reason

    back = store.read("test_0.6", start="20260110")
    assert len(back) == (df.day == "20260110").sum()
    assert set(back.state) == set(df[df.day == "20260110"].state)
    assert store.deployments().deployment.tolist() == ["test_0.6"]
    assert "level1detect" in status.summary(df).index.get_level_values(0)


def test_descendants(deployment):
    config = VISSSlib.tools.readSettings(str(deployment / "test_0.6.yaml"))
    d = status.descendants("level1match", config)
    assert d[0] == "level1match" and "level2track" in d and "allDone" in d
    assert "level1detect" not in d and "level2detect" not in d
    assert "level2detect" in status.descendants("level1detect", config)


def test_inheritOutdated(deployment):
    config = VISSSlib.tools.readSettings(str(deployment / "test_0.6.yaml"))

    def row(level, state):
        return dict(level=level, camera="leader", state=state, reason="")

    rows = [
        row("level1match", "complete"),
        row("level1track", "outdated"),
        row("level2match", "complete"),
        row("level2track", "complete"),
        row("allDone", "complete"),
    ]
    status._inheritOutdated(rows, config)
    st = {r["level"]: r["state"] for r in rows}
    assert st["level1match"] == "complete"
    assert st["level2match"] == "complete"
    assert st["level2track"] == "outdated"
    assert "level1track" in rows[3]["reason"]
    assert st["allDone"] == "outdated"


def test_statusLevelsLevel3(deployment):
    config = VISSSlib.tools.readSettings(str(deployment / "test_0.6.yaml"))
    config.level3.combinedRiming.processRetrieval = False
    assert "level3combinedRiming" not in status.statusLevels(config)
    config.level3.combinedRiming.processRetrieval = True
    assert "level3combinedRiming" in status.statusLevels(config)
    config.level1match.processL1match = False
    assert "level3combinedRiming" not in status.statusLevels(config)


def test_storeReplacesDays(tmp_path):
    import pandas as pd

    store = status.StatusStore(str(tmp_path / "s.sqlite"))

    def rows(day, levels):
        return pd.DataFrame(
            [
                dict(
                    day=day,
                    level=l,
                    camera="leader",
                    state="missing",
                    nFiles=0,
                    nReal=0,
                    nNoData=0,
                    nBroken=0,
                    nMissing=1,
                    newest=None,
                    reason="",
                )
                for l in levels
            ]
        )

    store.write("d", rows("20260101", ["level2track", "level3combinedRiming"]))
    store.write("d", rows("20260102", ["level2track", "level3combinedRiming"]))
    store.write("d", rows("20260101", ["level2track"]))
    df = store.read("d")
    assert set(df[df.day == "20260101"].level) == {"level2track"}
    assert len(df[df.day == "20260102"]) == 2


def test_level0Summary(deployment):
    config = VISSSlib.tools.readSettings(str(deployment / "test_0.6.yaml"))
    l0 = {r["camera"]: r for r in status.level0Summary(config, "20260110")}
    assert set(l0) == {"leader", "follower"}
    r = l0["leader"]
    assert r["nTxt"] >= r["nVideo"] >= 1 and r["videoBytes"] > 0
    assert r["nFrames"] > 0 and r["framesPerHour"] > 0
    # the test day has only a few files, so most of it is a gap
    assert r["gaps"]
    none = status.level0Summary(config, "20260109")
    assert all(x["nTxt"] == 0 and "no level0 files" in x["hint"] for x in none)


def test_level0Gaps():
    import datetime

    t = lambda s: datetime.datetime.strptime(s, "%Y%m%d-%H%M%S")  # noqa: E731
    starts = [
        t(f"20260110-{h:02d}{m:02d}00") for h in range(24) for m in range(0, 60, 10)
    ]
    assert status._l0Gaps(starts, "20260110", 600, True) == []
    full = starts
    starts = [s for s in starts if not (3 <= s.hour < 5)] + [t("20260110-031234")]
    assert status._l0Gaps(starts, "20260110", 600, True) == [
        "03:00-03:12",
        "03:22-05:00",
    ]
    assert status._l0Gaps(full[:6], "20260110", 600, True) == ["01:00-24:00"]
    assert status._l0Gaps(full[:6], "20260110", 600, False) == []
    assert status._l0Gaps(full[6:], "20260110", 600, False) == ["00:00-01:00"]
