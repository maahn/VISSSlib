import os
import cv2
import numpy as np
import pytest
import VISSSlib

pytestmark = pytest.mark.unit


def _ramp(E, delay, width, dark=12.0, gain=0.9):
    return dark + gain * np.clip(np.asarray(E, float) - delay, 0, width)


def test_estimateExposureDelay():
    E = np.arange(10, 200, 10)
    B = _ramp(E, 45.0, 60.0) + np.random.default_rng(1).normal(0, 0.3, len(E))
    res = VISSSlib.commissioning.estimateExposureDelay(E, B)
    assert res["delay"] == pytest.approx(45.0, abs=4)
    assert res["duration"] == pytest.approx(60.0, abs=8)
    assert res["dark"] == pytest.approx(12.0, abs=1)
    res = VISSSlib.commissioning.estimateExposureDelay(E, B, flashDuration=60)
    assert res["delay"] == pytest.approx(45.0, abs=4)


def test_estimateExposureDelay_flat():
    with pytest.raises(ValueError):
        VISSSlib.commissioning.estimateExposureDelay([10, 20, 30, 40], [10, 10, 10, 10])


def test_analyzeExposureScan(tmp_path):
    files = {}
    for e in range(20, 200, 20):
        fn = tmp_path / f"exp{e}.png"
        val = int(_ramp(e, 50.0, 60.0))
        cv2.imwrite(str(fn), np.full((32, 32), val, dtype=np.uint8))
        files[e] = str(fn)
    res = VISSSlib.commissioning.analyzeExposureScan(files)
    assert res["delay"] == pytest.approx(50.0, abs=6)


def _syntheticSharpPlane(peak, width=1280, n=40000, contrast=0.5, seed=0):
    """Particles with a lognormal blur whose upper tail rises near ``peak``."""
    rng = np.random.default_rng(seed)
    pos = rng.uniform(0, width, n)
    gain = 1 + contrast * np.exp(-((pos - peak) ** 2) / (2 * (width / 8) ** 2))
    blur = rng.lognormal(7, 1, n) * gain
    return pos, blur


@pytest.mark.parametrize("peak", [400, 640, 900])
def test_sharpPlaneOffset(peak):
    pos, blur = _syntheticSharpPlane(peak)
    res = VISSSlib.commissioning.sharpPlaneOffset(pos, blur, 1280, nBoot=30)
    assert res["clear"]
    assert res["offset"] == pytest.approx(peak - 640, abs=40)
    assert 0 < res["offset_err"] < 40


def test_sharpPlaneOffset_flat():
    for seed in range(3):
        pos, blur = _syntheticSharpPlane(640, contrast=0.0, seed=seed)
        res = VISSSlib.commissioning.sharpPlaneOffset(pos, blur, 1280, nBoot=30)
        assert not res["clear"]


def test_sharpPlaneOffset_edge():
    pos, blur = _syntheticSharpPlane(-200, contrast=1.0)
    res = VISSSlib.commissioning.sharpPlaneOffset(pos, blur, 1280, nBoot=0)
    assert not res["clear"]
    assert res["atEdge"] or res["offset"] < -500


def test_alignmentReport(tmp_path):
    import addict
    import xarray as xr

    width, height = 1280, 1024
    posY, blurL = _syntheticSharpPlane(864, seed=1)  # leader plane +224 px
    posX, blurF = _syntheticSharpPlane(608, seed=2)  # follower plane -32 px
    n = len(posY)
    pos = np.stack([posX, posY, np.zeros(n), np.zeros(n)])
    dat = xr.Dataset(
        {
            "position3D_centroid": (("dim3D", "pair_id"), pos),
            "blur": (("camera", "pair_id"), np.stack([blurL, blurF])),
        },
        coords={
            "dim3D": ["x", "y", "z", "z_rotated"],
            "camera": ["L", "F"],
        },
    )
    config = addict.Dict(
        leader="L",
        follower="F",
        frame_width=width,
        frame_height=height,
        calibration={"slope": 0.017},
    )
    rot = {"camera_phi": 7.5, "camera_theta": -13.8, "camera_Ofz": -232.0}
    rep = VISSSlib.commissioning.alignmentReport(dat, rot, config, nBoot=10)
    assert rep["leaderSharpPlane"]["offset"] == pytest.approx(224, abs=40)
    assert rep["followerSharpPlane"]["offset"] == pytest.approx(-32, abs=40)
    assert rep["leaderSharpPlane"]["offset_mm"] == pytest.approx(
        rep["leaderSharpPlane"]["offset"] / 17, rel=1e-6
    )
    assert "follower sideways (y axis)" in rep["moves"][0]
    assert "toward the leader's side" in rep["moves"][0]
    assert "leader sideways (x axis)" in rep["moves"][1]
    assert "away from the follower's side" in rep["moves"][1]
    assert "move follower down" in rep["moves"][2]
    assert rep["vertical"]["overlap"] == pytest.approx(1 - 232 / 1024)
    VISSSlib.commissioning.plotAlignment(
        rep, config, fname=tmp_path / "a.png", matchedDat=dat
    )
    assert (tmp_path / "a.png").exists()
    out = VISSSlib.commissioning._reportForYaml(rep, "a", "b")
    import yaml

    yaml.safe_dump(out)


def test_alignCameras(tmp_path):
    import shutil

    from helpers import get_test_data_path, readTestSettings

    readTestSettings("test_0.6/test_0.6.yaml")  # downloads data if missing
    src = f"{get_test_data_path()}/test_0.6"
    dst = tmp_path / "test_0.6"
    shutil.copytree(f"{src}/rawdata", dst / "rawdata")
    shutil.copy(f"{src}/test_0.6.yaml", dst)
    res = VISSSlib.commissioning.alignCameras(
        str(dst / "test_0.6.yaml"),
        "20260110-083000",
        "20260110-083000",
        outDir=str(tmp_path / "out"),
        seedKwargs=dict(minSamples4rot=10),
        nBoot=20,
    )
    rot = res["rotate"]["20260110-083000"]["transformation"]
    assert rot["camera_Ofz"] == pytest.approx(-20.3, abs=1)
    for key in ["leaderSharpPlane", "followerSharpPlane"]:
        assert res[key]["clear"]
        assert abs(res[key]["offset"]) < 80
    assert len(res["moves"]) == 3
    for f in ["plot", "report", "match"]:
        assert (tmp_path / "out" / res["files"][f].split("/")[-1]).exists()


def _acquisitionPC(tmp_path, generation="visss1"):
    """Layout of an acquisition computer with the sample data."""
    import shutil

    import yaml
    from helpers import get_test_data_path, readTestSettings

    readTestSettings("test_0.6/test_0.6.yaml")  # downloads data if missing
    raw = f"{get_test_data_path()}/test_0.6/rawdata/level0"
    outdir = tmp_path / "data" / "eriswil"
    for cam in ["leader_S1145792", "follower_S1143155"]:
        shutil.copytree(
            f"{raw}/visss11gb_visss_{cam}", outdir / f"visss11gb_visss_{cam}" / "data"
        )
    shutil.copy(
        next(
            (outdir / "visss11gb_visss_leader_S1145792/data/2026/01/10").glob("*.jpg")
        ),
        outdir / "visss_leader_latest_0.jpg",
    )
    acq = {
        "outdir": str(outdir),
        "site": "ERI",
        "fps": 140,
        "newfileinterval": 600,
        "storagethreads": 1,
        "camera": [
            {"name": "visss_leader", "serialnumber": "S1145792", "follower": False},
            {"name": "visss_follower", "serialnumber": "S1143155", "follower": True},
        ],
    }
    cfgDir = tmp_path / "visss_config" / generation
    cfgDir.mkdir(parents=True)
    (cfgDir / "eriswil_20260101.yaml").write_text(yaml.safe_dump(acq))
    visssYaml = tmp_path / ".visss.yaml"
    visssYaml.write_text(
        yaml.safe_dump({"configFile": str(cfgDir / "eriswil_20260101.yaml")})
    )
    return visssYaml


def test_settingsFromAcquisition(tmp_path):
    fname, s = VISSSlib.commissioning.settingsFromAcquisition(
        str(_acquisitionPC(tmp_path)), workDir=str(tmp_path / "products")
    )
    assert s["leader"] == "leader_S1145792" and s["follower"] == "follower_S1143155"
    assert s["computers"] == ["visss11gb", "visss11gb"] and s["visssGen"] == "visss"
    assert (s["frame_width"], s["frame_height"]) == (1280, 1024)
    assert s["site"] == "eriswil" and s["start"] == "2026-01-01"
    assert s["instrument"] == "lim_visss1" and s["nThreads"] == 1
    config = VISSSlib.tools.readSettings(fname)
    assert config.calibration.slope == 0.017 and config.model == "M1280"
    for cam in ["leader", "follower"]:
        files = VISSSlib.files.FindFiles("20260110", cam, config).listFiles("level0txt")
        assert len(files) == 1 and files[0].endswith("20260110-083000_0.txt")
    # again: the links are kept
    VISSSlib.commissioning.settingsFromAcquisition(
        str(tmp_path / ".visss.yaml"), workDir=str(tmp_path / "products")
    )


def test_settingsFromAcquisitionWithoutData(tmp_path):
    import shutil

    visssYaml = _acquisitionPC(tmp_path, generation="visss2")
    shutil.rmtree(tmp_path / "data" / "eriswil")  # nothing recorded yet
    _, s = VISSSlib.commissioning.settingsFromAcquisition(str(visssYaml), write=False)
    assert s["visssGen"] == "visss2" and s["model"] == "M2050"
    assert "detectTimingGlitches" in s["dataFixes"]


def test_alignCamerasRestartedRecording(tmp_path):
    """A follower restart during the leader file must not block the check."""
    import datetime
    import shutil

    from helpers import get_test_data_path, readTestSettings

    readTestSettings("test_0.6/test_0.6.yaml")  # downloads data if missing
    src = f"{get_test_data_path()}/test_0.6"
    dst = tmp_path / "test_0.6"
    shutil.copytree(f"{src}/rawdata", dst / "rawdata")
    shutil.copy(f"{src}/test_0.6.yaml", dst)
    day = dst / "rawdata/level0/visss11gb_visss_follower_S1143155/2026/01/10"
    for ext in ["txt", "mkv", "jpg"]:
        shutil.copy(
            day / f"visss11gb_visss_follower_S1143155_20260110-083000_0.{ext}",
            day / f"visss11gb_visss_follower_S1143155_20260110-083507_0.{ext}",
        )
    settings = str(dst / "test_0.6.yaml")
    with pytest.raises(RuntimeError, match="still being recorded"):
        VISSSlib.commissioning.alignCameras(
            settings,
            "20260110-083000",
            "20260110-083000",
            outDir=str(tmp_path / "out"),
            now=datetime.datetime(2026, 1, 10, 8, 39),
        )
    res = VISSSlib.commissioning.alignCameras(
        settings,
        "20260110-083000",
        "20260110-083000",
        outDir=str(tmp_path / "out"),
        seedKwargs=dict(minSamples4rot=10),
        nBoot=10,
    )
    rot = res["rotate"]["20260110-083000"]["transformation"]
    assert rot["camera_Ofz"] == pytest.approx(-20.3, abs=1)
    # the extra follower file was not touched
    config = VISSSlib.tools.readSettings(settings)
    ff = VISSSlib.files.FindFiles("20260110", "follower", config)
    assert len(ff.listFiles("level1detect")) == 1


def test_level0Complete(tmp_path):
    import datetime

    from helpers import makeSyntheticConfig

    config = makeSyntheticConfig(tmp_path)
    ff = VISSSlib.files.FindFiles("20260110", "leader", config)
    d = os.path.dirname(ff.fnamesPattern["level0txt"])
    os.makedirs(d)
    names = [
        f"{d}/testcomputer_visss_leader_test_20260110-{t}_0.txt"
        for t in ["083000", "084000"]
    ]
    for n in names:
        open(n, "w").close()
    now = datetime.datetime(2026, 1, 10, 8, 45)
    assert VISSSlib.commissioning.level0Complete(names[0], config, now=now)
    assert not VISSSlib.commissioning.level0Complete(names[1], config, now=now)
    later = datetime.datetime(2026, 1, 10, 8, 51, 1)
    assert VISSSlib.commissioning.level0Complete(names[1], config, now=later)
