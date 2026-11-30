import types

import numpy as np
import pytest
import xarray as xr
from VISSSlib.metadata import *
from VISSSlib.metadata import _repairTimeJumps

from helpers import get_test_data_path, get_test_path, readTestSettings


def _makeMetaDat(captureTimes):
    n = len(captureTimes)
    return xr.Dataset(
        {"dummy": ("capture_time", np.arange(n))},
        coords={"capture_time": np.asarray(captureTimes, dtype="int64")},
    )


class TestRepairTimeJumps:
    """Unit tests for metadata._repairTimeJumps, split out of getMetaData()
    so this control-flow logic can be tested without real video/csv files.
    """

    @pytest.mark.unit
    def test_no_jumps_leaves_data_untouched(self):
        config = types.SimpleNamespace(visssGen="visss")
        metaDat = _makeMetaDat([0, 1, 2, 3, 4])
        result, nDropped = _repairTimeJumps(metaDat, ["f.txt"], config)
        assert nDropped == 0
        assert len(result.capture_time) == 5

    @pytest.mark.unit
    def test_single_jump_drops_frame_and_neighbours(self):
        config = types.SimpleNamespace(visssGen="visss")
        # index 3 (value 1) is lower than index 2 (value 5) -> jump at position 2
        metaDat = _makeMetaDat([0, 3, 5, 1, 6, 7])
        result, nDropped = _repairTimeJumps(metaDat, ["f.txt"], config)
        assert nDropped == 3
        assert list(result.capture_time.values) == [0, 6, 7]

    @pytest.mark.unit
    def test_grouped_jumps_are_allowed(self):
        config = types.SimpleNamespace(visssGen="visss")
        # two adjacent backwards jumps (positions 2 and 3) form one group
        metaDat = _makeMetaDat([0, 3, 5, 2, 1, 6])
        result, nDropped = _repairTimeJumps(metaDat, ["f.txt"], config)
        assert nDropped > 0
        assert np.all(np.diff(result.capture_time.values) >= 0)

    @pytest.mark.unit
    def test_nonadjacent_jumps_raise(self):
        config = types.SimpleNamespace(visssGen="visss")
        # backwards jumps at two non-adjacent positions
        metaDat = _makeMetaDat([0, 5, 1, 6, 2, 7])
        with pytest.raises(AssertionError):
            _repairTimeJumps(metaDat, ["f.txt"], config)

    @pytest.mark.unit
    def test_too_many_jumps_raise(self):
        config = types.SimpleNamespace(visssGen="visss")
        # 20 consecutive backwards steps -> nJumps >= 20
        metaDat = _makeMetaDat(list(range(21, 0, -1)))
        with pytest.raises(AssertionError, match="more than 20"):
            _repairTimeJumps(metaDat, ["f.txt"], config)

    @pytest.mark.unit
    def test_visss2_single_jump_not_yet_implemented(self):
        config = types.SimpleNamespace(visssGen="visss2")
        metaDat = _makeMetaDat([0, 5, 1, 6])
        with pytest.raises(RuntimeError, match="develop fix"):
            _repairTimeJumps(metaDat, ["f.txt"], config)

    @pytest.mark.unit
    def test_visss2_multiple_jumps_raise_not_implemented(self):
        config = types.SimpleNamespace(visssGen="visss2")
        metaDat = _makeMetaDat([0, 5, 1, 6, 2, 7])
        with pytest.raises(NotImplementedError):
            _repairTimeJumps(metaDat, ["f.txt"], config)

    @pytest.mark.unit
    def test_unknown_visssGen_raises(self):
        config = types.SimpleNamespace(visssGen="somethingElse")
        metaDat = _makeMetaDat([0, 5, 1, 6])
        with pytest.raises(RuntimeError, match="unknown VISSS generation"):
            _repairTimeJumps(metaDat, ["f.txt"], config)


class TestMeta(object):
    @pytest.fixture(autouse=True)
    def setup_files(self):
        self.config = readTestSettings("test_0.6/test_0.6.yaml")
        self.testPath = get_test_data_path()
        yield

    def testEvents(self):
        case = "20260110"
        dat = createEvent(
            case, "leader", self.config, skipExisting=False, writeNc=False
        )
        assert np.isclose(dat.cameraTemperature.mean(), 35.8633728)
        for var in [
            "blocking",
            "brightnessMean",
            "brightnessStd",
            "cameraTemperature",
            "capture_firsttime",
            "capture_lasttime",
            "capture_starttime",
            "configuration",
            "event",
            "filename",
            "gitBranch",
            "gitTag",
            "hostname",
            "ptpStatus",
            "serialnumber",
            "transferMaxBlockSize",
            "transferQueueCurrentBlockCount",
        ]:
            assert var in dat.data_vars

    def testMetaFrames(self):
        case = "20260110"
        dat = createMetaFrames(
            case, "leader", self.config, skipExisting=False, writeNc=False
        )

        assert np.isclose(dat.nMovingPixel.mean(), 61.05675239)
        for var in [
            "capture_id",
            "nMovingPixel",
            "nThread",
            "queue_size",
            "record_id",
            "record_time",
        ]:
            assert var in dat.data_vars


class TestGetEventsStatusMerge:
    """getEvents must keep the per-file "newfile" events when merging the
    status-file events (pandas >= 3 reads the status events with its own
    "str" dtype, which xarray could not merge, so all "newfile" events were
    silently replaced by the status events).
    """

    @staticmethod
    def _setup(tmp_path, monkeypatch):
        import matplotlib.pyplot as plt
        from addict import Dict

        import VISSSlib.metadata as metadata

        fileStart = np.datetime64("2026-01-10T01:00:00")

        def fakeHeader(fname, returnLasttime=False):
            return (
                fileStart,  # record_starttime
                "0.3",  # asciiVersion
                "v1",  # gitTag
                "main",  # gitBranch
                fileStart,  # capture_starttime
                fileStart,  # capture_firsttime
                fileStart + np.timedelta64(10, "m"),  # capture_lasttime
                100,  # last_id
                "12345",  # serialnumber
                "config",  # configuration
                "host",  # hostname
                30.0,  # cameraTemperature
                0,  # transferQueueCurrentBlockCount
                1,  # transferMaxBlockSize
                "ptp",  # ptpStatus
            )

        monkeypatch.setattr(metadata, "_readHeaderData", fakeHeader)

        fname0Txt = str(tmp_path / "test_20260110-010000.txt")
        plt.imsave(fname0Txt.replace("txt", "jpg"), np.zeros((8, 8)), cmap="gray")

        fname0status = tmp_path / "status.txt"
        fname0status.write_text(
            "2026-01-10T00:00:00.000, 1, start, cpp\n"
            "2026-01-10T23:00:00.000, 2, terminate, user\n"
        )

        config = Dict(
            movieExtension="mkv", site="test", level1detect={"height_offset": 0}
        )
        return metadata, fname0Txt, str(fname0status), config

    @pytest.mark.unit
    def test_status_events_are_object_dtype(self, tmp_path, monkeypatch):
        metadata, _, fname0status, _ = self._setup(tmp_path, monkeypatch)
        statusDat = metadata._readStatusEvents(fname0status)
        assert statusDat.event.dtype == object
        assert list(statusDat.event.values) == ["start-cpp", "terminate-user"]

    @pytest.mark.unit
    def test_newfile_events_survive_merge(self, tmp_path, monkeypatch):
        metadata, fname0Txt, fname0status, config = self._setup(tmp_path, monkeypatch)
        events = metadata.getEvents([fname0Txt], config, fname0status=fname0status)
        assert list(events.event.values) == [
            "start-cpp",
            "newfile",
            "terminate-user",
        ]
        assert np.isnat(events.capture_starttime.values).sum() == 2

    @pytest.mark.unit
    def test_status_only_without_files(self, tmp_path, monkeypatch):
        metadata, _, fname0status, config = self._setup(tmp_path, monkeypatch)
        events = metadata.getEvents([], config, fname0status=fname0status)
        assert list(events.event.values) == ["start-cpp", "terminate-user"]
