import types

import numpy as np
import pytest
import VISSSlib
import xarray as xr
from VISSSlib.distributions import *
from VISSSlib.distributions import (
    _applyBlurThreshold,
    _sharpTailBlur,
    _blurThreshold,
    _preprocess,
    _selectAtMaxArea,
)

from helpers import get_test_data_path, get_test_path, readTestSettings

nSample = 100
seed = 0


class TestPreprocess:
    """Regression test for a confirmed bug (found while QC-ing lim24_v1):
    _preprocess's except block used to discard the real exception entirely
    and raise a bare, unchained KeyError, masking the actual cause (e.g. a
    missing/older-schema variable) behind a generic exception type. It
    must now let the original exception propagate unchanged.
    """

    @pytest.mark.unit
    def test_preprocess_preserves_original_exception(self):
        # no "pair_id" coord and no "pid" variable to rename -- this hits
        # the `dat.rename(pid="pair_id")` branch, which raises a ValueError
        # (not a KeyError), proving the fix doesn't just coincidentally
        # re-surface the same exception type as before.
        dat = xr.Dataset({"foo": ("x", np.arange(3))})
        dat.encoding["source"] = "synthetic_test_source.nc"
        with pytest.raises(ValueError):
            _preprocess(dat)


class TestSelectAtMaxArea:
    """cameratrack="maxArea" takes every variable from the single
    (camera, track_step) observation with the largest area of a track."""

    @pytest.mark.unit
    def test_selectAtMaxArea(self):
        area = np.array(
            [
                [[1.0, 2.0, 3.0], [4.0, 9.0, 5.0]],  # max 9 -> camera 1, step 1
                [[7.0, 2.0, np.nan], [4.0, 1.0, 5.0]],  # max 7 -> camera 0, step 0
                [[np.nan] * 3, [np.nan] * 3],  # no valid area
            ]
        )
        dims = ("track_id", "camera", "track_step")
        dat = xr.Dataset(
            {
                "area": (dims, area),
                "Dmax": (dims, area * 10),
                "velocity": (
                    ("track_id", "track_step"),
                    [[0, 1, 2], [3, 4, 5], [6, 7, 8]],
                ),
            },
            coords={
                "track_id": [10, 11, 12],
                "camera": ["l", "f"],
                "track_step": [0, 1, 2],
            },
        )
        res = _selectAtMaxArea(dat)
        np.testing.assert_array_equal(res.area.values[:2], [9, 7])
        np.testing.assert_array_equal(res.Dmax.values[:2], [90, 70])
        np.testing.assert_array_equal(res.velocity.values[:2], [1, 3])
        assert np.isnan(res.area.values[2])
        assert np.isnan(res.Dmax.values[2])
        assert np.isnan(res.velocity.values[2])
        assert set(res.dims) == {"track_id"}


def _blurConfig(visssGen="visss", blurTable=None):
    """Minimal config for _applyBlurThreshold (visssGen, level2.blurTable)."""
    return types.SimpleNamespace(
        visssGen=visssGen, level2=types.SimpleNamespace(blurTable=blurTable)
    )


class TestBlurThreshold:
    """Unit tests for distributions._blurThreshold/_applyBlurThreshold,
    split out of _createLevel2part so this filtering logic (pure function
    of an already-loaded level1dat) can be tested without real
    level1detect files.
    """

    @pytest.mark.unit
    @pytest.mark.parametrize("visssGen", ["visss", "visss2", "visss3"])
    def test_blurThreshold_known_generations(self, visssGen):
        thresh = _blurThreshold(visssGen)
        assert np.isnan(thresh[0])
        assert len(thresh) > 350  # must cover the Dmax<=350 filter range
        assert np.all(np.isfinite(thresh[1:]))

    @pytest.mark.unit
    def test_blurThreshold_unknown_generation_raises(self):
        with pytest.raises(ValueError, match="not supported"):
            _blurThreshold("visss99")

    def _makeLevel1dat(self, dmax, blur):
        n = len(dmax)
        return xr.Dataset(
            {
                "Dmax": ("pair_id", np.asarray(dmax, dtype=float)),
                "blur": ("pair_id", np.asarray(blur, dtype=float)),
            },
            coords={"pair_id": np.arange(n)},
        )

    @pytest.mark.unit
    def test_applyBlurThreshold_keeps_sharp_particles(self):
        config = _blurConfig()
        thresh = _blurThreshold("visss")
        # Dmax=10 -> threshold from the table; well above it is "sharp"
        level1dat = self._makeLevel1dat(
            dmax=[10, 10], blur=[thresh[10] + 100, thresh[10] + 200]
        )
        result = _applyBlurThreshold(level1dat, config, "dummy.nc")
        assert result is not None
        assert len(result.pair_id) == 2
        assert "blur" not in result.data_vars

    @pytest.mark.unit
    def test_applyBlurThreshold_drops_blurry_particles(self):
        config = _blurConfig()
        thresh = _blurThreshold("visss")
        level1dat = self._makeLevel1dat(
            dmax=[10, 10], blur=[thresh[10] - 100, thresh[10] + 100]
        )
        result = _applyBlurThreshold(level1dat, config, "dummy.nc")
        assert len(result.pair_id) == 1

    @pytest.mark.unit
    def test_applyBlurThreshold_drops_oversized_particles(self):
        config = _blurConfig()
        thresh = _blurThreshold("visss")
        # Dmax > 350 is dropped outright, regardless of blur
        level1dat = self._makeLevel1dat(dmax=[10, 400], blur=[thresh[10] + 100, 1e9])
        result = _applyBlurThreshold(level1dat, config, "dummy.nc")
        assert len(result.pair_id) == 1
        assert result.Dmax.item() == 10

    @pytest.mark.unit
    def test_applyBlurThreshold_returns_none_when_all_filtered(self):
        config = _blurConfig()
        thresh = _blurThreshold("visss")
        level1dat = self._makeLevel1dat(dmax=[10], blur=[thresh[10] - 100])
        result = _applyBlurThreshold(level1dat, config, "dummy.nc")
        assert result is None


import numpy as np
import pytest
from VISSSlib.metadata import *

from helpers import get_test_data_path, get_test_path, readTestSettings


class TestL2(object):
    @pytest.fixture(autouse=True)
    def setup_files(self):
        self.config = readTestSettings("test_0.6/test_0.6.yaml")
        self.testPath = get_test_data_path()
        yield

    def testL2Detect(self):
        case = "20260110"
        dat, _ = createLevel2detect(
            case,
            "leader",
            self.config,
            skipExisting=False,
            writeNc=False,
            doPlot=False,
            doParticlePlot=False,
        )
        assert np.isclose(dat.PSD.mean(), 438.8838501)
        assert np.isclose(dat.M6.mean(), 5.05424415e-20)
        assert np.isclose(dat.angle_mean.mean(), 75.70424652)
        for var in [
            "D32",
            "D43",
            "D_bins_left",
            "D_bins_right",
            "Dequiv_mean",
            "Dequiv_std",
            "Dmax_mean",
            "Dmax_std",
            "M1",
            "M2",
            "M3",
            "M4",
            "M6",
            "N0_star_32",
            "N0_star_43",
            "Ntot",
            "PSD",
            "angle_dist",
            "angle_mean",
            "angle_std",
            "areaConsideringHoles_dist",
            "areaConsideringHoles_mean",
            "areaConsideringHoles_std",
            "area_dist",
            "area_mean",
            "area_std",
            "aspectRatio_dist",
            "aspectRatio_mean",
            "aspectRatio_std",
            "blockedPixelRatio",
            "blowingSnowRatio",
            "complexityBW_dist",
            "complexityBW_mean",
            "complexityBW_std",
            "counts",
            "extent_dist",
            "extent_mean",
            "extent_std",
            "nParticles",
            "normalizedRimeMass_dist",
            "normalizedRimeMass_mean",
            "normalizedRimeMass_std",
            "obs_volume",
            "perimeterConsideringHoles_dist",
            "perimeterConsideringHoles_mean",
            "perimeterConsideringHoles_std",
            "perimeter_dist",
            "perimeter_mean",
            "perimeter_std",
            "qualityFlags",
            "solidity_dist",
            "solidity_mean",
            "solidity_std",
        ]:
            assert var in dat.data_vars

        # unlike match/track, _createLevel2part's detect branch explicitly
        # deletes the size-definition-within-its-own-bin column (see
        # distributions.py _binTimeAndSize) instead of leaving a half-NaN
        # Dmax_dist/Dequiv_dist behind - assert it stays gone rather than
        # reappearing as an accidental side effect of a future refactor.
        assert "Dmax_dist" not in dat.data_vars
        assert "Dequiv_dist" not in dat.data_vars

    def testL2Match(self):
        case = "20260110"
        dat, _ = createLevel2match(
            case,
            self.config,
            skipExisting=False,
            writeNc=False,
            doPlot=False,
            doParticlePlot=False,
        )
        assert np.isclose(dat.PSD.mean(), 4228.98486328, rtol=0.02)
        # M6 (~D^6) is dominated by the single largest particle in this
        # tiny test fixture (only ~60 nonzero bins spanning ~10 orders
        # of magnitude), so the few-percent cross-platform Dmax noise
        # already tolerated in testL1Detect gets raised to the 6th power
        assert np.isclose(dat.M6.mean(), 3.32397295e-20, rtol=0.25)
        # angle_mean has only ~90 non-NaN samples out of 25920 in this
        # fixture, and cv2's ellipse-fit angle is inherently noisy for
        # near-circular/small particles, so its mean over so few samples
        # is highly sensitive to the same contour-fit drift as contourFFT
        assert np.isclose(dat.angle_mean.mean(), 78.70565796, rtol=0.2)
        for var in [
            "D32",
            "D43",
            "D_bins_left",
            "D_bins_right",
            "Dequiv_mean",
            "Dequiv_std",
            "Dmax_mean",
            "Dmax_std",
            "M1",
            "M2",
            "M3",
            "M4",
            "M6",
            "N0_star_32",
            "N0_star_43",
            "Ntot",
            "PSD",
            "angle_dist",
            "angle_mean",
            "angle_std",
            "areaConsideringHoles_dist",
            "areaConsideringHoles_mean",
            "areaConsideringHoles_std",
            "area_dist",
            "area_mean",
            "area_std",
            "aspectRatio_dist",
            "aspectRatio_mean",
            "aspectRatio_std",
            "blockedPixelRatio",
            "blowingSnowRatio",
            "complexityBW_dist",
            "complexityBW_mean",
            "complexityBW_std",
            "counts",
            "extent_dist",
            "extent_mean",
            "extent_std",
            "matchScore_mean",
            "matchScore_std",
            "nParticles",
            "normalizedRimeMass_dist",
            "normalizedRimeMass_mean",
            "normalizedRimeMass_std",
            "obs_volume",
            "observationsRatio",
            "perimeterConsideringHoles_dist",
            "perimeterConsideringHoles_mean",
            "perimeterConsideringHoles_std",
            "perimeter_dist",
            "perimeter_mean",
            "perimeter_std",
            "qualityFlags",
            "solidity_dist",
            "solidity_mean",
            "solidity_std",
        ]:
            assert var in dat.data_vars

        # Dmax_dist/Dequiv_dist are a side effect of the size-definition
        # loop in _createLevel2part (distributions.py _binTimeAndSize):
        # only the size_definition slice matching their own name is
        # populated, the other is left NaN. Assert the structure explicitly
        # so a refactor that drops or over-populates these fields gets
        # caught here instead of only showing up as a diff against real
        # production data.
        assert "Dmax_dist" in dat.data_vars
        assert "Dequiv_dist" in dat.data_vars
        assert np.isfinite(dat.Dmax_dist.sel(size_definition="Dmax")).any()
        assert np.isnan(dat.Dmax_dist.sel(size_definition="Dequiv")).all()
        assert np.isfinite(dat.Dequiv_dist.sel(size_definition="Dequiv")).any()
        assert np.isnan(dat.Dequiv_dist.sel(size_definition="Dmax")).all()

    def testL2Track(self):
        case = "20260110"
        # regenerate the level1track input with the current tracker so the
        # test does not depend on the version that produced the downloaded
        # test data (level2track needs e.g. track_expectedLength)
        from VISSSlib import files
        from VISSSlib.tracking import trackParticles

        fl = files.FindFiles(case, self.config.leader, self.config)
        for fname in fl.listFiles("level1detect"):
            trackParticles(fname, self.config, skipExisting=False)
        dat, _ = createLevel2track(
            case,
            self.config,
            skipExisting=False,
            writeNc=False,
            doPlot=False,
        )
        # regression values are for the original four cameratrack entries
        # (mean over all entries would change with every new entry)
        old4 = dat.sel(cameratrack=["max", "mean", "min", "std"])
        assert np.isclose(old4.PSD.mean(), 4219.70556641)
        assert np.isclose(old4.M6.mean(), 2.45204412e-20)
        assert np.isclose(old4.angle_mean.mean(), 66.32055664)
        assert np.isclose(dat.track_completeness.mean(), 0.48645067)

        # maxArea: all variables from the observation with the largest area
        assert list(dat.cameratrack.values) == [
            "max",
            "mean",
            "min",
            "std",
            "maxArea",
        ]
        # the area itself is by construction the same as for "max"
        np.testing.assert_allclose(
            dat.area_mean.sel(cameratrack="maxArea"),
            dat.area_mean.sel(cameratrack="max"),
        )
        # other variables come from a single view, so cannot exceed the max
        assert (
            (
                dat.Dmax_mean.sel(cameratrack="maxArea")
                <= dat.Dmax_mean.sel(cameratrack="max") * (1 + 1e-6)
            )
            .where(dat.Dmax_mean.sel(cameratrack="max").notnull(), True)
            .all()
        )
        assert dat.aspectRatio_mean.sel(cameratrack="maxArea").notnull().any()
        for var in [
            "D32",
            "D43",
            "D_bins_left",
            "D_bins_right",
            "Dequiv_mean",
            "Dequiv_std",
            "Dmax_mean",
            "Dmax_std",
            "M1",
            "M2",
            "M3",
            "M4",
            "M6",
            "N0_star_32",
            "N0_star_43",
            "Ntot",
            "PSD",
            "angle_dist",
            "angle_mean",
            "angle_std",
            "areaConsideringHoles_dist",
            "areaConsideringHoles_mean",
            "areaConsideringHoles_std",
            "area_dist",
            "area_mean",
            "area_std",
            "aspectRatio_dist",
            "aspectRatio_mean",
            "aspectRatio_std",
            "blockedPixelRatio",
            "blowingSnowRatio",
            "complexityBW_dist",
            "complexityBW_mean",
            "complexityBW_std",
            "counts",
            "extent_dist",
            "extent_mean",
            "extent_std",
            "matchScore_mean",
            "matchScore_std",
            "nParticles",
            "normalizedRimeMass_dist",
            "normalizedRimeMass_mean",
            "normalizedRimeMass_std",
            "obs_volume",
            "observationsRatio",
            "perimeterConsideringHoles_dist",
            "perimeterConsideringHoles_mean",
            "perimeterConsideringHoles_std",
            "perimeter_dist",
            "perimeter_mean",
            "perimeter_std",
            "qualityFlags",
            "solidity_dist",
            "solidity_mean",
            "solidity_std",
            "track_angle_dist",
            "track_angle_mean",
            "track_angle_std",
            "track_completeness",
            "track_length_mean",
            "track_length_std",
            "velocity_dist",
            "velocity_mean",
            "velocity_std",
        ]:
            assert var in dat.data_vars

        # same Dmax_dist/Dequiv_dist half-NaN structure as testL2Match, see
        # comment there.
        assert "Dmax_dist" in dat.data_vars
        assert "Dequiv_dist" in dat.data_vars
        assert np.isfinite(dat.Dmax_dist.sel(size_definition="Dmax")).any()
        assert np.isnan(dat.Dmax_dist.sel(size_definition="Dequiv")).all()
        assert np.isfinite(dat.Dequiv_dist.sel(size_definition="Dequiv")).any()
        assert np.isnan(dat.Dequiv_dist.sel(size_definition="Dmax")).all()


class TestVolume(object):
    def test_VolumeInterpolation(self):
        width = 1280
        height = 1024

        maxSharpnessSizes = tuple()
        maxSharpnessLeader = tuple()
        maxSharpnessFollower = tuple()
        correctForSmallOnes = False

        np.random.seed(seed)
        phi, theta, Of_z = np.random.random(3)
        minDmax, maxDmax = 0, 20
        sizeBins = tuple(np.linspace(minDmax, maxDmax))
        D_highRes, V_highRes = VISSSlib.distributions._estimateVolumes(
            width,
            height,
            correctForSmallOnes,
            phi,
            theta,
            Of_z,
            sizeBins,
            maxSharpnessSizes,
            maxSharpnessLeader,
            maxSharpnessFollower,
            nSteps=21,
            interpolate=True,
        )
        D_lowRes, V_lowRes = VISSSlib.distributions._estimateVolumes(
            width,
            height,
            correctForSmallOnes,
            phi,
            theta,
            Of_z,
            sizeBins,
            maxSharpnessSizes,
            maxSharpnessLeader,
            maxSharpnessFollower,
            nSteps=2,
            interpolate=True,
        )

        assert np.all(np.abs(V_lowRes - V_highRes) / V_highRes < 1e-2)

    def test_volumeEstimate(self):
        width = 1280
        height = 1024

        # no rotation!
        phi, theta, Of_z = 0, 0, 0

        V = VISSSlib.distributions._estimateVolume(width, height, phi, theta, Of_z)

        assert np.isclose(V, width * width * height)


class TestBlurScale:
    """Unit tests for the blur scale used to compensate a camera with lower contrast
    (distributions._sharpTailBlur, _applyBlurThreshold(blurScale=...))."""

    @pytest.mark.unit
    def test_sharpTailBlur_uses_75th_percentile_of_8_to_16_px(self):
        rng = np.random.default_rng(0)
        dmax = np.concatenate([np.full(1000, 10.0), np.full(1000, 30.0)])
        blur = np.concatenate([np.linspace(1, 1001, 1000), np.full(1000, 1e6)])
        value, n = _sharpTailBlur(dmax, blur)
        assert n == 1000
        assert value == pytest.approx(np.percentile(np.linspace(1, 1001, 1000), 75))

    @pytest.mark.unit
    def test_sharpTailBlur_too_few_particles_returns_nan(self):
        value, n = _sharpTailBlur(np.full(10, 10.0), np.full(10, 100.0))
        assert n == 10
        assert np.isnan(value)

    @pytest.mark.unit
    def test_applyBlurThreshold_blurScale_lowers_threshold(self):
        config = _blurConfig()
        thresh = _blurThreshold("visss")
        # blur is 40% below the table: dropped as is, kept once the threshold is scaled by 0.5
        level1dat = xr.Dataset(
            {
                "Dmax": ("pair_id", np.array([10.0])),
                "blur": ("pair_id", np.array([0.6 * thresh[10]])),
            },
            coords={"pair_id": np.arange(1)},
        )
        assert _applyBlurThreshold(level1dat.copy(), config, "dummy.nc") is None
        result = _applyBlurThreshold(
            level1dat.copy(), config, "dummy.nc", blurScale=0.5
        )
        assert result is not None and len(result.pair_id) == 1

    @pytest.mark.unit
    def test_sharpTailBlur_excludes_glints(self):
        # 500 sharp particles plus 3500 blurry sun glints: the glints would pull
        # the 75th percentile down unless they are excluded
        dmax = np.full(4000, 10.0)
        blur = np.concatenate([np.full(500, 1000.0), np.full(3500, 100.0)])
        glint = np.concatenate([np.zeros(500, bool), np.ones(3500, bool)])
        assert _sharpTailBlur(dmax, blur)[0] == pytest.approx(100.0)
        value, n = _sharpTailBlur(dmax, blur, exclude=glint)
        assert n == 500
        assert value == pytest.approx(1000.0)


class TestSunGlintFlag:
    @pytest.mark.unit
    def test_unpackQualityFlags_includes_sunGlint_and_old_files_stay_valid(self):
        import pandas as pd
        from VISSSlib import tools

        time = pd.date_range("2025-04-25", periods=3, freq="1min")
        # seven flags as in files created before the sunGlint bit: highest bit unused
        old = np.packbits(
            np.array(
                [[0, 0, 0, 1, 0, 0, 0], [0, 0, 0, 0, 0, 0, 1], [0] * 7], dtype=bool
            ),
            axis=-1,
        ).squeeze()
        q = tools.unpackQualityFlags(xr.DataArray(old, coords=[time], dims=["time"]))
        assert list(q.flag.values)[-1] == "sunGlint"
        assert int(q.sel(flag="sunGlint").sum()) == 0
        assert int(q.sel(flag="blowingSnow").sum()) == 1
        assert int(q.sel(flag="zResidualTooWide").sum()) == 1

        new = np.packbits(
            np.array([[0] * 7 + [1], [0] * 8, [1] + [0] * 7], dtype=bool), axis=-1
        ).squeeze()
        q = tools.unpackQualityFlags(xr.DataArray(new, coords=[time], dims=["time"]))
        assert q.sel(flag="sunGlint").values.tolist() == [1, 0, 0]
        assert q.sel(flag="recordingFailed").values.tolist() == [0, 0, 1]
