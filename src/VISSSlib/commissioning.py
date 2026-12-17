"""Helpers for bringing a new VISSS instrument into operation.

See :doc:`commissioning` for the step-by-step guide these functions belong to.
"""

import cv2
import numpy as np
from loguru import logger as log


def brightnessOfFile(fname, nFrames=20, heightOffset=0):
    """
    Mean gray-scale brightness of an image or a video.

    Parameters
    ----------
    fname : str
        Image (jpg, png, ...) or video (mkv, mov, ...) file.
    nFrames : int, optional
        Maximum number of frames averaged for a video (default 20).
    heightOffset : int, optional
        Number of rows at the top of each frame to ignore, e.g. the
        annotation strip written by the data acquisition (default 0; use
        ``config.level1detect.height_offset``).

    Returns
    -------
    float
        Mean pixel value (0-255) over all used frames.
    """
    cap = cv2.VideoCapture(str(fname))
    means = []
    while len(means) < nFrames:
        ok, frame = cap.read()
        if not ok:
            break
        if frame.ndim == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        means.append(frame[heightOffset:].mean())
    cap.release()
    if len(means) == 0:
        raise IOError(f"Could not read any frame from {fname}")
    return float(np.mean(means))


def estimateExposureDelay(exposure, brightness, flashDuration=None):
    """
    Estimate the delay between exposure start and the backlight flash.

    The backlight is triggered at the start of the leader's exposure and
    lights up after a fixed delay for a fixed duration. The camera only
    collects light while its exposure is open, so the brightness of a scene
    recorded with exposure time :math:`E` is

    .. math::
        B(E) = B_0 + g \\cdot \\mathrm{clip}(E - d, 0, w)

    with the dark level :math:`B_0`, the delay :math:`d`, the effective flash
    duration :math:`w` and the gain :math:`g`. The parameters are obtained by
    a grid search over :math:`d` and :math:`w`; :math:`B_0` and :math:`g`
    follow from linear least squares for each pair.

    Parameters
    ----------
    exposure : array_like
        Exposure times of the test recordings [microseconds]. At least 4 values;
        they should bracket the transition from dark to fully lit.
    brightness : array_like
        Mean brightness for each exposure time, see :func:`brightnessOfFile`.
    flashDuration : float, optional
        If the flash duration is known [microseconds], it is kept fixed instead
        of being estimated.

    Returns
    -------
    dict
        ``delay`` and ``duration`` [microseconds], ``dark`` and ``bright``
        (brightness before the flash and with the complete flash captured),
        ``rmse`` of the fit and ``fit`` (modelled brightness at ``exposure``).
        ``saturated`` is True if the brightest recording is close to 255; in
        this case the gain is underestimated and ``duration`` is not reliable.
    """
    E = np.asarray(exposure, dtype=float)
    B = np.asarray(brightness, dtype=float)
    if E.shape != B.shape or E.ndim != 1 or len(E) < 4:
        raise ValueError("need matching 1D exposure and brightness, at least 4 values")
    order = np.argsort(E)
    E, B = E[order], B[order]

    span = E[-1] - E[0]
    delays = np.linspace(E[0] - 0.1 * span, E[-1], 400)
    if flashDuration is None:
        durations = np.linspace(span / 200, 1.1 * span, 200)
    else:
        durations = [float(flashDuration)]

    best = None
    for d in delays:
        for w in durations:
            x = np.clip(E - d, 0, w)
            # constant x (e.g. flash completely inside all exposures) cannot
            # separate dark level and gain
            if np.ptp(x) == 0:
                continue
            A = np.vstack([np.ones_like(x), x]).T
            coef, *_ = np.linalg.lstsq(A, B, rcond=None)
            # require a real brightness increase; for constant brightness
            # lstsq returns a gain of +-1e-16 from rounding errors
            if coef[1] * np.ptp(x) <= 1e-9 * max(1.0, np.abs(B).max()):
                continue
            err = np.sqrt(np.mean((A @ coef - B) ** 2))
            if best is None or err < best[0] - 1e-12:
                best = (err, d, w, coef)
    if best is None:
        raise ValueError("brightness does not increase with exposure time")
    err, d, w, (b0, g) = best
    result = dict(
        delay=float(d),
        duration=float(w),
        dark=float(b0),
        bright=float(b0 + g * min(w, E[-1] - d)),
        rmse=float(err),
        fit=b0 + g * np.clip(E - d, 0, w),
        saturated=bool(B.max() > 250),
    )
    if result["saturated"]:
        log.warning(
            "Brightest recording is saturated, reduce lens aperture or "
            "backlight intensity and repeat."
        )
    return result


def plotExposureScan(exposure, brightness, result, fname=None):
    """
    Plot measured brightness versus exposure time with the fit of
    :func:`estimateExposureDelay`.

    Parameters
    ----------
    exposure, brightness : array_like
        As passed to :func:`estimateExposureDelay`.
    result : dict
        Return value of :func:`estimateExposureDelay`.
    fname : str, optional
        If given, the figure is saved here.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt

    E = np.asarray(exposure, dtype=float)
    order = np.argsort(E)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(E, brightness, "ko", label="measured")
    ax.plot(E[order], np.asarray(result["fit"])[order], "r-", label="fit")
    ax.axvline(result["delay"], color="b", ls=":")
    ax.set_xlabel("exposure time [µs]")
    ax.set_ylabel("mean brightness")
    ax.set_title(
        f"delay {result['delay']:.1f} µs, flash duration {result['duration']:.1f} µs"
    )
    ax.legend()
    fig.tight_layout()
    if fname is not None:
        fig.savefig(fname, dpi=150)
    return fig


def analyzeExposureScan(files, heightOffset=0, nFrames=20, flashDuration=None):
    """
    Estimate the exposure delay from recordings at different exposure times.

    Parameters
    ----------
    files : dict
        Maps exposure time [microseconds] to the recorded image or video
        file (or a list of files, which are averaged).
    heightOffset, nFrames
        See :func:`brightnessOfFile`.
    flashDuration : float, optional
        See :func:`estimateExposureDelay`.

    Returns
    -------
    dict
        Result of :func:`estimateExposureDelay` extended by ``exposure`` and
        ``brightness``.
    """
    exposure = np.array(sorted(files), dtype=float)
    brightness = []
    for e in sorted(files):
        fnames = files[e]
        if isinstance(fnames, (str, bytes)) or not hasattr(fnames, "__iter__"):
            fnames = [fnames]
        brightness.append(
            np.mean([brightnessOfFile(f, nFrames, heightOffset) for f in fnames])
        )
    brightness = np.array(brightness)
    result = estimateExposureDelay(exposure, brightness, flashDuration)
    result["exposure"] = exposure
    result["brightness"] = brightness
    return result


# ---------------------------------------------------------------------------
# Camera alignment
# ---------------------------------------------------------------------------
#
# Reference frame (see :doc:`matching`): right-handed, z points to the ground,
# x = leader image X, z = leader image Y, y = frame_width - follower image X.
# Hence the leader looks along -y (it sits on the +y side of the observation
# volume) and the follower looks along -x (it sits on the +x side), provided
# the camera images are not mirrored.
#
# The sharp (depth-of-field) plane of the leader is a plane y = const. It should
# lie in the middle of the follower's field of view, y = frame_width / 2, and
# vice versa for the follower (x = const in the middle of the leader's field of
# view). An offset dy of the leader's sharp plane is removed by moving the
# follower sideways by +dy along y (toward the leader's side), an offset dx of
# the follower's sharp plane by moving the leader sideways by +dx along x
# (toward the follower's side).


def findLevel0File(timestamp, camera, config):
    """
    Find the level0 txt file of a camera that starts at a given time.

    Parameters
    ----------
    timestamp : str
        Start time of the file, ``YYYYMMDD-HHMMSS``.
    camera : str
        ``"leader"``, ``"follower"`` or a camera name.
    config : dict or str
        VISSS settings.

    Returns
    -------
    str
        Path of the level0txt file (thread 0 if the camera uses threads).
    """
    from . import files, tools

    config = tools.readSettings(config)
    fnames = sorted(files.FindFiles(timestamp, camera, config).listFiles("level0txt"))
    if len(fnames) == 0:
        raise FileNotFoundError(f"no level0txt file of {camera} found for {timestamp}")
    return fnames[0]


def _peakProfile(x, values, bins, percentile, minPerBin):
    """Percentile of ``values`` in bins of ``x``; NaN for sparse bins."""
    idx = np.digitize(x, bins) - 1
    prof = np.full(len(bins) - 1, np.nan)
    for ii in range(len(bins) - 1):
        vv = values[idx == ii]
        if len(vv) >= minPerBin:
            prof[ii] = np.percentile(vv, percentile)
    return prof


def _fitPeak(centers, prof, width):
    """
    Fit ``b + a * exp(-(x - mu)^2 / (2 s^2))`` to a profile.

    Returns ``(mu, a, b, s)`` or None if the fit fails.
    """
    from scipy.optimize import curve_fit

    ok = np.isfinite(prof)
    if ok.sum() < 5:
        return None
    xx, yy = centers[ok], prof[ok]

    def gauss(x, mu, a, b, s):
        return b + a * np.exp(-((x - mu) ** 2) / (2 * s**2))

    # start from the maximum of the 3-bin running mean
    smooth = np.convolve(yy, np.ones(3) / 3, mode="same")
    smooth[0], smooth[-1] = yy[0], yy[-1]
    p0 = [xx[np.argmax(smooth)], np.ptp(yy), yy.min(), width / 6]
    bounds = ([0, 0, 0, width / 40], [width, np.inf, np.inf, 2 * width])
    try:
        popt, _ = curve_fit(gauss, xx, yy, p0=p0, bounds=bounds, maxfev=5000)
    except (RuntimeError, ValueError):
        return None
    return popt


def sharpPlaneOffset(
    position,
    blur,
    width,
    percentile=90,
    nBins=20,
    minPerBin=20,
    nBoot=200,
    minContrast=0.1,
    maxErrFrac=0.05,
    seed=0,
):
    """
    Locate the sharp plane of a camera along the viewing axis.

    Particles in the sharp plane of a camera have a large blur value
    (variance of the Laplacian; large = sharp). The position of each particle
    along the viewing axis of this camera is taken from the other camera. The
    blur percentile is computed in bins of that position and a Gaussian with
    offset is fitted; its centre is the sharp plane. A high percentile is used
    because most particles are out of focus, so the median hardly changes with
    position.

    Parameters
    ----------
    position : array_like
        Particle position along the viewing axis [px], 0 ... ``width``.
    blur : array_like
        Blur value of the same particles in the camera to be checked.
    width : float
        Width of the field of view of the other camera [px]; the target is
        ``width / 2``.
    percentile : float, optional
        Blur percentile per bin (default 90).
    nBins : int, optional
        Number of bins across ``width`` (default 20).
    minPerBin : int, optional
        Bins with fewer particles are ignored (default 20).
    nBoot : int, optional
        Number of bootstrap samples for the uncertainty (default 200; 0 to
        skip).
    minContrast : float, optional
        Minimum contrast of the fitted curve inside the field of view,
        ``(max - min) / min``, for a clear peak (default 0.1).
    maxErrFrac : float, optional
        Maximum bootstrap uncertainty of the peak, as fraction of ``width``,
        for a clear peak (default 0.05; ignored if ``nBoot`` is 0).
    seed : int, optional
        Seed of the bootstrap random generator.

    Returns
    -------
    dict
        ``peak`` (sharp plane position [px]), ``offset`` (``peak - width/2``
        [px]), ``offset_err`` (bootstrap standard deviation [px]),
        ``contrast`` (see ``minContrast``), ``atEdge`` (peak within one bin of
        the edge of the field of view; the offset is then a lower bound),
        ``clear`` (fit converged, contrast and uncertainty within limits, peak
        not at the edge), ``nParticles``, and ``centers``/``profile``/``fit`` for
        plotting. ``peak`` and ``offset`` are NaN if the fit fails.
    """
    position = np.asarray(position, dtype=float)
    blur = np.asarray(blur, dtype=float)
    ok = np.isfinite(position) & np.isfinite(blur)
    position, blur = position[ok], blur[ok]

    bins = np.linspace(0, width, nBins + 1)
    centers = (bins[:-1] + bins[1:]) / 2
    prof = _peakProfile(position, blur, bins, percentile, minPerBin)
    popt = _fitPeak(centers, prof, width)

    res = dict(
        peak=np.nan,
        offset=np.nan,
        offset_err=np.nan,
        contrast=0.0,
        atEdge=False,
        clear=False,
        nParticles=int(len(position)),
        centers=centers,
        profile=prof,
        fit=None,
    )
    if popt is None:
        return res
    mu, a, b, s = popt
    res["peak"] = float(mu)
    res["offset"] = float(mu - width / 2)
    res["atEdge"] = bool((mu < bins[1]) or (mu > bins[-2]))
    res["fit"] = b + a * np.exp(-((centers - mu) ** 2) / (2 * s**2))
    # contrast of the fit inside the field of view; a / b alone explodes for
    # wide, background-free fits
    res["contrast"] = float(np.ptp(res["fit"]) / max(res["fit"].min(), 1e-12))

    if nBoot > 0:
        rng = np.random.default_rng(seed)
        mus = []
        for _ in range(nBoot):
            ii = rng.integers(0, len(position), len(position))
            pp = _peakProfile(position[ii], blur[ii], bins, percentile, minPerBin)
            pb = _fitPeak(centers, pp, width)
            if pb is not None:
                mus.append(pb[0])
        if len(mus) > 1:
            res["offset_err"] = float(np.std(mus))

    clear = (res["contrast"] >= minContrast) and not res["atEdge"]
    if nBoot > 0:
        clear = clear and (res["offset_err"] <= maxErrFrac * width)
    res["clear"] = bool(clear)
    return res


def alignmentReport(matchedDat, rotate, config, **kwargs):
    """
    Derive the camera moves needed for a good alignment from level1match data.

    Parameters
    ----------
    matchedDat : xarray.Dataset
        Matched particles (level1match), with ``position3D_centroid`` and
        ``blur``.
    rotate : dict-like
        Retrieved rotation with ``camera_phi``, ``camera_theta`` and
        ``camera_Ofz``.
    config : dict
        VISSS settings; ``calibration.slope`` [px/µm] converts to mm.
    **kwargs
        Passed to :func:`sharpPlaneOffset`.

    Returns
    -------
    dict
        ``leaderSharpPlane`` / ``followerSharpPlane``: results of
        :func:`sharpPlaneOffset`; ``moves``: list of human-readable
        instructions; ``vertical``: Ofz and the overlap of the fields of view;
        ``rotation``: roll and pitch of the follower.
    """
    width = config.frame_width
    slope = config.calibration.slope
    pos = matchedDat.position3D_centroid
    leader, follower = config.leader, config.follower

    def toMM(px):
        if slope is None or not np.isfinite(px):
            return np.nan
        return float(px / slope / 1000)

    res = {}
    res["leaderSharpPlane"] = sharpPlaneOffset(
        pos.sel(dim3D="y").values,
        matchedDat.blur.sel(camera=leader).values,
        width,
        **kwargs,
    )
    res["followerSharpPlane"] = sharpPlaneOffset(
        pos.sel(dim3D="x").values,
        matchedDat.blur.sel(camera=follower).values,
        width,
        **kwargs,
    )
    for key in ["leaderSharpPlane", "followerSharpPlane"]:
        r = res[key]
        r["offset_mm"] = toMM(r["offset"])
        r["offset_err_mm"] = toMM(r["offset_err"])

    moves = []
    for key, cam, other, axis in [
        ("leaderSharpPlane", "follower", "leader", "y"),
        ("followerSharpPlane", "leader", "follower", "x"),
    ]:
        r = res[key]
        planeOf = "leader" if key == "leaderSharpPlane" else "follower"
        if not np.isfinite(r["offset"]):
            moves.append(f"{planeOf} sharp plane: no peak found, check the data")
            continue
        direction = "toward" if r["offset"] > 0 else "away from"
        txt = (
            f"move {cam} sideways ({axis} axis) {abs(r['offset_mm']):.1f} "
            f"± {r['offset_err_mm']:.1f} mm {direction} the {other}'s side "
            f"({r['offset']:+.0f} px; puts the {planeOf}'s sharp plane in the "
            f"middle of the {cam}'s field of view)"
        )
        if r["atEdge"]:
            txt += " -- peak at the edge of the field of view, move is a lower bound"
        elif not r["clear"]:
            txt += f" -- NO CLEAR PEAK (contrast {r['contrast']:.2f}), do not trust"
        moves.append(txt)

    Ofz = float(rotate["camera_Ofz"])
    res["vertical"] = dict(
        Ofz=Ofz,
        Ofz_mm=toMM(Ofz),
        overlap=float(max(0.0, 1 - abs(Ofz) / config.frame_height)),
    )
    # z points down: z_L = z_F + Ofz, so moving the follower down by d changes
    # Ofz by +d
    vdir = "down" if Ofz < 0 else "up"
    moves.append(
        f"move follower {vdir} {abs(toMM(Ofz)):.1f} mm ({-Ofz:+.0f} px along z) to "
        f"align heights (vertical overlap now {res['vertical']['overlap']:.0%})"
    )
    res["rotation"] = dict(
        roll_deg=float(rotate["camera_phi"]),
        pitch_deg=float(rotate["camera_theta"]),
    )
    res["moves"] = moves
    return res


def plotAlignment(report, config, fname=None, matchedDat=None):
    """
    Plot the sharp-plane profiles of :func:`alignmentReport`.

    Parameters
    ----------
    report : dict
        Return value of :func:`alignmentReport`.
    config : dict
        VISSS settings.
    fname : str, optional
        If given, the figure is saved here.
    matchedDat : xarray.Dataset, optional
        If given, the particles are shown in the background.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt

    width = config.frame_width
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, key, axis, cam, other in [
        (axs[0], "leaderSharpPlane", "y", config.leader, "follower"),
        (axs[1], "followerSharpPlane", "x", config.follower, "leader"),
    ]:
        r = report[key]
        if matchedDat is not None:
            ax.plot(
                matchedDat.position3D_centroid.sel(dim3D=axis).values,
                matchedDat.blur.sel(camera=cam).values,
                ".",
                color="0.75",
                ms=1,
                rasterized=True,
                zorder=0,
            )
        ax.plot(r["centers"], r["profile"], "o-", color="C0", label="blur percentile")
        if r["fit"] is not None:
            ax.plot(r["centers"], r["fit"], "-", color="C1", label="fit")
            ax.axvline(r["peak"], color="C1", ls="--", label="sharp plane")
        ax.axvline(width / 2, color="C2", label="target")
        top = np.nanmax(r["profile"]) if np.any(np.isfinite(r["profile"])) else 1
        ax.set_ylim(0, 2 * top)
        ax.set_xlim(0, width)
        ax.set_xlabel(f"{axis} position [px] (from {other})")
        ax.set_ylabel(f"blur of {key.replace('SharpPlane', '')}")
        flag = "" if r["clear"] else " (unclear)"
        ax.set_title(
            f"{key.replace('SharpPlane', '')} sharp plane: "
            f"{r['offset']:+.0f} px = {r['offset_mm']:+.1f} mm{flag}"
        )
        ax.legend(fontsize="small")
    v = report["vertical"]
    fig.suptitle(
        f"Ofz {v['Ofz']:+.0f} px = {v['Ofz_mm']:+.1f} mm, "
        f"roll {report['rotation']['roll_deg']:+.2f}°, "
        f"pitch {report['rotation']['pitch_deg']:+.2f}°"
    )
    fig.tight_layout()
    if fname is not None:
        fig.savefig(fname, dpi=120)
    return fig


def _fileStart(fname):
    """Start time (UTC) from a level0 file name."""
    import datetime
    import os
    import re

    m = re.search(r"([0-9]{8}-[0-9]{6})", os.path.basename(fname))
    return datetime.datetime.strptime(m.group(1), "%Y%m%d-%H%M%S")


def level0Complete(fname0, config, now=None):
    """
    Whether a level0 file is fully recorded.

    A file is complete when a newer file of the same camera exists (the
    acquisition started the next one) or when it started more than
    ``newFileInt`` + 1 min ago. The time in the file names is UTC.
    """
    import datetime
    import os

    from . import files

    now = now or datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)
    start = _fileStart(fname0)
    if now - start > datetime.timedelta(seconds=float(config.newFileInt) + 60):
        return True
    fn = files.Filenames(fname0, config)
    others = files.FindFiles(fn.case.split("-")[0], fn.camera, config).listFiles(
        "level0txt"
    )
    return any(
        _fileStart(f) > start
        for f in others
        if os.path.basename(f) != os.path.basename(fname0)
    )


def alignmentDir(config, leaderTime=None):
    """
    Default output directory of :func:`alignCameras`.

    ``pathQuicklooks`` with level ``commissioning``; with ``leaderTime`` the
    sub-directory of that run.
    """
    import os

    from . import __version__, tools

    config = tools.readSettings(config)
    base = config.pathQuicklooks.format(
        level="commissioning",
        version=".".join(__version__.split(".")[:2]),
        site=config.site,
    )
    return base if leaderTime is None else os.path.join(base, leaderTime)


def alignCameras(
    settings,
    leaderTime,
    followerTime,
    outDir=None,
    skipExisting=True,
    seedKwargs=None,
    now=None,
    **kwargs,
):
    """
    Check the alignment of a new or moved VISSS from one pair of files.

    Runs level1detect for one leader and one follower file, estimates the
    camera rotation from scratch (:func:`VISSSlib.matching.manualRotationEstimate`,
    no daily metaRotation needed), matches the particles with it and derives
    the camera moves with :func:`alignmentReport`.

    The level1detect files are written to the normal product tree; the
    matched particles, the report and the plot go to ``outDir``, not to the
    level1match tree, so that regular processing is not affected.

    Parameters
    ----------
    settings : str or dict
        VISSS settings.
    leaderTime, followerTime : str
        Start times ``YYYYMMDD-HHMMSS`` of the leader and follower files. They
        usually differ because the recording is started manually. The files
        must overlap in time and should be complete.
    outDir : str, optional
        Output directory; default ``pathQuicklooks`` with level
        ``commissioning``, sub-directory ``leaderTime``.
    skipExisting : bool, optional
        Skip level1detect if it exists (default True).
    now : datetime, optional
        Current time (UTC) for the completeness check of the files (tests).
    seedKwargs : dict, optional
        Passed to :func:`VISSSlib.matching.manualRotationEstimate`, e.g.
        ``minSamples4rot`` for files with few particles.
    **kwargs
        Passed to :func:`alignmentReport`.

    Returns
    -------
    dict
        The report of :func:`alignmentReport` plus ``rotate`` (snippet for the
        ``rotate`` section of the settings file) and ``files``.
    """
    import datetime
    import os

    import pandas as pd
    import yaml

    from . import detection, files, matching, tools

    config = tools.readSettings(settings)
    if outDir is None:
        outDir = alignmentDir(config, leaderTime)
    os.makedirs(outDir, exist_ok=True)

    # only the two chosen files are compared (no other overlapping follower
    # files, e.g. after a restart of the recording); both must be complete
    fnamesL1 = {}
    for camera, timestamp in [("leader", leaderTime), ("follower", followerTime)]:
        fname0 = findLevel0File(timestamp, camera, config)
        if not level0Complete(fname0, config, now=now):
            ready = _fileStart(fname0) + datetime.timedelta(
                seconds=float(config.newFileInt) + 60
            )
            raise RuntimeError(
                f"{os.path.basename(fname0)} is still being recorded; try again "
                f"after {ready:%H:%M} UTC or choose an earlier file"
            )
        log.info(f"level1detect of {camera}: {fname0}")
        detection.detectParticles(fname0, config, skipExisting=skipExisting)
        fnamesL1[camera] = files.Filenames(fname0, config).fname.level1detect
        if not os.path.isfile(fnamesL1[camera]):
            raise RuntimeError(f"level1detect failed for {fname0}")
    # metaEvents are (re)built by matchParticles when level0 files are newer

    log.info("estimating rotation from scratch")
    # a new or moved instrument can be misaligned by several degrees, more
    # than the blind start of manualRotationEstimate can handle
    seed = matching.manualRotationEstimate(
        leaderTime,
        config,
        followerFiles=[fnamesL1["follower"]],
        **{"robustSeed": True, **(seedKwargs or {})},
    )
    seed = seed[leaderTime]
    if seed is None:
        raise RuntimeError(
            "rotation estimate failed (too few matched particles?); "
            "use files with more (larger) particles"
        )

    log.info("matching particles")
    out = matching.matchParticles(
        fnamesL1["leader"],
        config,
        rotate=pd.Series(seed["transformation"]),
        rotate_err=pd.Series(seed["transformation_err"]),
        doRot=True,
        writeNc=False,
        skipExisting=False,
        followerFiles=[fnamesL1["follower"]],
    )
    matchedDat, rot, rotErr = out[1], out[2], out[3]
    if matchedDat is None:
        raise RuntimeError("matching failed, see log")

    report = alignmentReport(matchedDat, rot, config, **kwargs)
    rotRounded = {k: round(float(v), 6) for k, v in dict(rot).items()}
    rotErrRounded = {k: round(float(v), 6) for k, v in dict(rotErr).items()}
    report["rotate"] = {
        leaderTime: {
            "transformation": rotRounded,
            "transformation_err": rotErrRounded,
        }
    }

    fnameNc = os.path.join(outDir, f"alignment_match_{leaderTime}.nc")
    fnamePng = os.path.join(outDir, f"alignment_{leaderTime}.png")
    fnameYaml = os.path.join(outDir, f"alignment_{leaderTime}.yaml")
    tools.to_netcdf2(matchedDat, config, fnameNc)
    plotAlignment(report, config, fname=fnamePng, matchedDat=matchedDat)
    report["files"] = dict(
        level1detect=fnamesL1, match=fnameNc, plot=fnamePng, report=fnameYaml
    )
    with open(fnameYaml, "w") as f:
        yaml.safe_dump(_reportForYaml(report, leaderTime, followerTime), f)

    for m in report["moves"]:
        log.info(m)
    return report


def _reportForYaml(report, leaderTime, followerTime):
    """Plain-type subset of the report for writing to YAML."""
    keep = ["peak", "offset", "offset_err", "offset_mm", "offset_err_mm"]
    keep += ["contrast", "atEdge", "clear", "nParticles"]

    def clean(v):
        if isinstance(v, (np.floating, float)):
            return None if not np.isfinite(v) else round(float(v), 3)
        if isinstance(v, (np.bool_, bool)):
            return bool(v)
        if isinstance(v, (np.integer, int)):
            return int(v)
        return v

    out = dict(leaderTime=leaderTime, followerTime=followerTime)
    for key in ["leaderSharpPlane", "followerSharpPlane"]:
        out[key] = {k: clean(report[key][k]) for k in keep}
    out["vertical"] = {k: clean(v) for k, v in report["vertical"].items()}
    out["rotation"] = {k: clean(v) for k, v in report["rotation"].items()}
    out["moves"] = list(report["moves"])
    out["rotate"] = report.get("rotate", {})
    out["files"] = report.get("files", {})
    return out


# ---------------------------------------------------------------------------
# Settings from the data acquisition configuration
# ---------------------------------------------------------------------------

#: values per hardware generation that the acquisition config does not hold,
#: for cameras that are not in a known instrument (layers.findInstrument);
#: calibration from the last sphere calibrations (sample.yaml: HYY/SAIL for
#: VISSS, nyaalesund_v6: NYA 20230323 for VISSS2). Replace with a new
#: calibration when there is one.
GENERATION_DEFAULTS = {
    "visss": dict(model="M1280", calibration={"slope": 0.017, "slope_err": 0.00001}),
    "visss2": dict(
        model="M2050",
        calibration={"slope": 0.02311, "slope_err": 0.00003},
        dataFixes=["makeCaptureTimeEvenBothCameras", "detectTimingGlitches"],
    ),
}


def _imageSize(fname):
    img = cv2.imread(str(fname), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    return int(img.shape[1]), int(img.shape[0])


def settingsFromAcquisition(visssYaml="~/.visss.yaml", workDir=None, write=True):
    """
    VISSSlib settings for the data on an acquisition computer.

    Reads ``~/.visss.yaml`` of the VISSS acquisition software and the
    acquisition config it points to, and derives:

    * ``leader``/``follower`` from the cameras' serial numbers,
    * ``computers`` and ``visssGen`` from the camera folders in ``outdir``
      (``<host>_<generation>_<camera>``; otherwise from the host name and the
      ``visss1``/``visss2``/... folder of the config file),
    * ``fps``, ``newFileInt``, ``nThreads`` from the acquisition config,
    * ``frame_width``/``frame_height`` from ``visss_leader_latest_0.jpg``
      (minus the information strip, ``level1detect.height_offset``),
    * ``site`` and ``start`` from the config file name (``site_YYYYMMDD.yaml``),
    * ``model``, ``calibration`` and ``dataFixes`` from
      :data:`GENERATION_DEFAULTS`.

    The raw data are in ``outdir/<camera folder>/data/YYYY/...``; VISSSlib
    expects ``<path>/<camera folder>/YYYY/...``. So ``rawdata/`` in
    ``workDir`` gets a symbolic link per camera. Raw data are only read.

    Parameters
    ----------
    visssYaml : str, optional
        Acquisition settings with ``configFile`` (default ``~/.visss.yaml``).
    workDir : str, optional
        Where the settings file, the links and all products go; default
        ``~/visss_products/<name>``.
    write : bool, optional
        Write the settings file and create the links (default True).

    Returns
    -------
    (str, dict)
        Path of the settings file and the settings.
    """
    import datetime
    import glob
    import os
    import re
    import socket

    import yaml

    visssYaml = os.path.expanduser(visssYaml)
    with open(visssYaml) as f:
        configFile = yaml.safe_load(f)["configFile"]
    configFile = os.path.expanduser(configFile)
    with open(configFile) as f:
        acq = yaml.safe_load(f)

    stem = os.path.splitext(os.path.basename(configFile))[0]
    m = re.match(r"^(.*?)_?([0-9]{8})?$", stem)
    name = stem
    siteName = (m.group(1) or acq.get("site", "site")).lower()
    start = None
    if m.group(2):
        start = datetime.datetime.strptime(m.group(2), "%Y%m%d").date()

    cams = {}
    for cam in acq["camera"]:
        role = "follower" if cam.get("follower") else "leader"
        cams[role] = f"{role}_{cam['serialnumber']}"
    if set(cams) != {"leader", "follower"}:
        raise ValueError(f"{configFile}: need one leader and one follower camera")

    outdir = os.path.expanduser(acq["outdir"])
    folders = {}
    computers = []
    gens = set()
    for role in ["leader", "follower"]:
        found = sorted(glob.glob(os.path.join(outdir, f"*_{cams[role]}")))
        found = [f for f in found if os.path.isdir(f)]
        if found:
            folder = os.path.basename(found[0])
            host, gen = folder[: -len(cams[role]) - 1].rsplit("_", 1)
        else:
            host = socket.gethostname()
            genDir = os.path.basename(os.path.dirname(configFile))
            gen = "visss" if genDir in ["visss", "visss1"] else genDir
            folder = f"{host}_{gen}_{cams[role]}"
        folders[role] = folder
        computers.append(host)
        gens.add(gen)
    if len(gens) != 1:
        raise ValueError(f"cameras of different generations: {gens}")
    gen = gens.pop()

    from .tools import DEFAULT_SETTINGS

    size = _imageSize(os.path.join(outdir, "visss_leader_latest_0.jpg"))
    if size is not None:
        # the images carry the information strip of the acquisition on top
        size = (size[0], size[1] - DEFAULT_SETTINGS["level1detect"]["height_offset"])
    else:
        size = (1280, 1024)
        log.warning("no visss_leader_latest_0.jpg in outdir; assuming 1280x1024 pixels")

    if workDir is None:
        workDir = os.path.join("~", "visss_products", name)
    workDir = os.path.abspath(os.path.expanduser(workDir))
    rawdata = os.path.join(workDir, "rawdata")

    settings = {
        "computers": computers,
        "leader": cams["leader"],
        "follower": cams["follower"],
        "visssGen": gen,
        "fps": acq["fps"],
        "frame_width": size[0],
        "frame_height": size[1],
        "newFileInt": int(acq.get("newfileinterval", 600)),
        "nThreads": int(acq.get("storagethreads", 1)),
        "path": rawdata,
        "pathOut": os.path.join(workDir, "visss_{version}", "{level}"),
        "pathQuicklooks": os.path.join(workDir, "quicklooks", "{level}"),
        "site": siteName,
        "name": f"{siteName} ({stem})",
        "start": str(start or datetime.date.today()),
        "end": "today",
        "level3": {"combinedRiming": {"processRetrieval": False}},
    }
    from .layers import findInstrument

    instrument = findInstrument(
        cams["leader"], cams["follower"], gen, settings["start"]
    )
    defaults = dict(GENERATION_DEFAULTS.get(gen, {}))
    if instrument is not None:
        # cameras, model and calibration come from the instrument file
        settings["instrument"] = instrument
        defaults.pop("model", None)
        defaults.pop("calibration", None)
    elif gen not in GENERATION_DEFAULTS:
        log.warning(f"no defaults for {gen}: set model and calibration by hand")
    settings.update(defaults)

    fname = os.path.join(workDir, f"{name}.yaml")
    if write:
        os.makedirs(rawdata, exist_ok=True)
        for role, folder in folders.items():
            target = os.path.join(outdir, folder)
            if os.path.isdir(os.path.join(target, "data")):
                target = os.path.join(target, "data")
            link = os.path.join(rawdata, folder)
            if os.path.islink(link):
                if os.readlink(link) == target:
                    continue
                os.remove(link)
            os.symlink(target, link)
        header = (
            f"# made by VISSSlib.commissioning.settingsFromAcquisition from\n"
            f"# {configFile} on {datetime.date.today()}.\n"
            + (
                f"# calibration: of instrument {instrument}.\n"
                if instrument is not None
                else f"# calibration: default of {gen}; replace after a sphere "
                "calibration.\n"
            )
        )
        with open(fname, "w") as f:
            f.write(header)
            yaml.safe_dump(settings, f, sort_keys=False, allow_unicode=True)
        log.info(f"wrote {fname}")
    return fname, settings
