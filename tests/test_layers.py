"""Unit tests of the settings layers (layers.py, tools.readSettings)."""

import pytest
import yaml

from VISSSlib import layers, tools

pytestmark = pytest.mark.unit

BASE = {
    "computers": ["c1", "c1"],
    "fps": 250,
    "frame_height": 1024,
    "frame_width": 1440,
    "nThreads": 1,
    "path": "/raw/{level}",
    "pathOut": "/out/{level}",
    "pathQuicklooks": "/ql/{level}",
    "site": "test",
    "name": "Test",
}


def _write(tmp_path, name="deployment.yaml", **settings):
    content = dict(BASE)
    content.update(settings)
    fname = tmp_path / name
    fname.write_text(yaml.safe_dump(content))
    return str(fname)


def test_generationProfile(tmp_path):
    config = tools.readSettings(
        _write(
            tmp_path,
            visssGen="visss3",
            leader="leader_A",
            follower="follower_B",
            start="2025-01-01",
            end="2025-02-01",
        )
    )
    assert config.model == "M2050"
    assert config.level2.complexityCoefficients[0] == 1.22888785
    assert config.level1track.velocityGuess.area.intercept == 1.441
    assert config.settingsSources[0].endswith("generations/visss3.yaml")


def test_instrumentPeriod(tmp_path):
    # after the follower was replaced: cameras of the second period,
    # calibration carried over from the first one
    config = tools.readSettings(
        _write(tmp_path, instrument="lim_visss3", start="2025-06-16", end="today")
    )
    assert config.visssGen == "visss3"
    assert config.leader == "leader_H2212528"
    assert config.follower == "follower_H2750517"
    assert config.calibration.slope == pytest.approx(0.0214096, rel=1e-5)
    assert config.instruments == ["leader_H2212528", "follower_H2750517"]

    config = tools.readSettings(
        _write(tmp_path, instrument="lim_visss3", start="2023-12-05", end="2024-07-23")
    )
    assert config.leader == "leader_H2212557"


def test_instrumentPeriodChangeWithinDeployment(tmp_path):
    fname = _write(
        tmp_path, instrument="lim_visss3", start="2024-06-01", end="2025-01-01"
    )
    with pytest.raises(layers.SettingsError, match="split the deployment"):
        tools.readSettings(fname)


def test_instrumentCameraNames(tmp_path):
    # old role names are fine as long as the serial matches
    config = tools.readSettings(
        _write(
            tmp_path,
            instrument="lim_visss1",
            leader="trigger_S1145792",
            start="2021-07-01",
            end="2022-07-31",
        )
    )
    assert config.leader == "trigger_S1145792"
    assert config.follower == "follower_S1143155"
    fname = _write(
        tmp_path,
        instrument="lim_visss1",
        leader="leader_S0000000",
        start="2021-07-01",
        end="2022-07-31",
    )
    with pytest.raises(layers.SettingsError, match="not camera S1145792"):
        tools.readSettings(fname)


def test_instrumentGenerationMismatch(tmp_path):
    fname = _write(
        tmp_path,
        instrument="lim_visss1",
        visssGen="visss2",
        start="2021-07-01",
        end="2021-08-01",
    )
    with pytest.raises(layers.SettingsError, match="differs from the generation"):
        tools.readSettings(fname)


def test_deploymentOverridesInstrument(tmp_path):
    config = tools.readSettings(
        _write(
            tmp_path,
            instrument="lim_visss2",
            start="2025-06-28",
            end="today",
            calibration={"slope": 0.03, "slope_err": 0.001},
        )
    )
    assert config.calibration.slope == 0.03


def test_include(tmp_path):
    (tmp_path / "rotate.yaml").write_text(
        yaml.safe_dump(
            {
                "rotate": {"20250101-000000": {"transformation": {"camera_Ofz": 1.0}}},
                "dataFixes": ["detectTimingGlitches"],
                "fps": 100,
            }
        )
    )
    config = tools.readSettings(
        _write(
            tmp_path,
            visssGen="visss",
            leader="leader_A",
            follower="follower_B",
            start="2025-01-01",
            end="today",
            include=["rotate.yaml"],
            rotate={"20250201-000000": {"transformation": {"camera_Ofz": 2.0}}},
            dataFixes=["frameMapping"],
        )
    )
    assert set(config.rotate) == {"20250101-000000", "20250201-000000"}
    assert config.fps == 250  # the deployment file wins
    assert "detectTimingGlitches" in config.dataFixes
    assert "frameMapping" in config.dataFixes
    assert "removeFlippedCaptureTimeFrames" in config.dataFixes  # default fix


def test_envVariables(tmp_path, monkeypatch):
    monkeypatch.setenv("VISSS_TEST_USER", "user:token")
    config = tools.readSettings(
        _write(
            tmp_path,
            visssGen="visss",
            leader="leader_A",
            follower="follower_B",
            start="2025-01-01",
            end="today",
            aux={"ARM": {"user": "${VISSS_TEST_USER}"}},
        )
    )
    assert config.aux.ARM.user == "user:token"
    monkeypatch.delenv("VISSS_TEST_USER")
    with pytest.raises(layers.SettingsError, match="VISSS_TEST_USER"):
        tools.readSettings(str(tmp_path / "deployment.yaml"))


def test_legacyNames(tmp_path):
    config = tools.readSettings(
        _write(
            tmp_path,
            visssGen="visss",
            leader="leader_A",
            follower="follower_B",
            start="2025-01-01",
            end="today",
            mosaicFrameMappingFallback=True,
            dataFixes=["mosaicFrameMapping"],
        )
    )
    assert config.frameMappingFallback is True
    assert "frameMapping" in config.dataFixes
    assert "mosaicFrameMapping" not in config.dataFixes


def test_legacySiteDataFixes(tmp_path):
    config = tools.readSettings(
        _write(
            tmp_path,
            visssGen="visss",
            leader="leader_A",
            follower="follower_B",
            start="2020-01-01",
            end="2020-02-01",
            site="mosaic",
        )
    )
    assert "captureTimeUnreliable" in config.dataFixes
    assert "noStatusFiles" in config.dataFixes


def test_redundantKeys(tmp_path):
    fname = _write(
        tmp_path,
        instrument="lim_visss2",
        visssGen="visss2",
        leader="leader_S1242799",
        model="M2050",
        start="2025-06-28",
        end="today",
        calibration={"slope": 0.02311, "slope_err": 0.00003},
    )
    keys = {k for k, _ in layers.redundantKeys(fname, tools.DEFAULT_SETTINGS)}
    assert {
        ("visssGen",),
        ("leader",),
        ("model",),
        ("calibration", "slope"),
    } <= keys
    assert ("fps",) not in keys
    text = tools.showSettings(fname)
    assert "lim_visss2.yaml" in text and "slope: 0.02311" in text
