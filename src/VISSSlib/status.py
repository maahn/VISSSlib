"""
Processing status of a deployment: which days and levels are complete,
partial, missing, out of date, broken, without data, or accepted as unfixable.

The files on disk stay the record of what is done. This module only reads
them through :class:`VISSSlib.products.DataProduct` (it does not glob or stat
files on its own) and can keep a snapshot in an SQLite file that can be thrown
away and rebuilt at any time (:class:`StatusStore`).
"""

import datetime
import os
import re
import shutil
import sqlite3
import tempfile
from typing import Any

import numpy as np
from loguru import logger as log

from . import files, tools

#: States in order of severity (used for colours and summaries).
STATES = [
    "complete",  # all files there and up to date
    "noinput",  # no input data for this day (e.g. instrument off)
    "nodata",  # processed, but no data (only .nodata sentinels), e.g. no snow
    "waiting",  # last days of a live deployment, data may still arrive
    "accepted",  # problem listed in knownIssues or as bad period
    "outdated",  # files there, but older than parents or parents incomplete
    "partial",  # some files missing
    "missing",  # all files missing
    "broken",  # at least one .broken.txt sentinel
]

PROBLEM_STATES = ["outdated", "partial", "missing", "broken"]

#: levels that are not processing products
_SKIP_LEVELS = ["level0", "level0txt"]


def camerasForLevel(level, config=None):
    """
    Cameras for which a level is produced.

    Leader-only levels (``leaderOnly`` in :data:`tools.LEVEL_REGISTRY`) produce
    one combined file keyed by the leader camera; all others exist per camera.

    Parameters
    ----------
    level : str
        Level name.
    config : dict, optional
        Not used, kept for symmetry with other helpers.

    Returns
    -------
    list of str
        ``["leader"]`` or ``["leader", "follower"]``.
    """
    if tools.LEVEL_REGISTRY[level].get("leaderOnly", False):
        return ["leader"]
    return ["leader", "follower"]


def statusLevels(config):
    """
    Levels shown in the status table of a deployment, in processing order.

    Matching levels are left out if ``level1match.processL1match`` is False,
    level3combinedRiming also if ``level3.combinedRiming.processRetrieval``
    is False (the same rule as for the parents of allDone).
    """
    matchLevels = [
        "metaRotation",
        "level1match",
        "level1track",
        "level2match",
        "level2track",
    ]
    levels = []
    for level in tools.LEVEL_REGISTRY:
        if level in _SKIP_LEVELS:
            continue
        if level in matchLevels and not config.level1match.processL1match:
            continue
        if level == "level3combinedRiming" and not (
            config.level1match.processL1match
            and config.level3.combinedRiming.processRetrieval
        ):
            continue
        levels.append(level)
    return levels


def descendants(level, config):
    """
    A level and all levels that depend on it, in processing order.

    Parameters
    ----------
    level : str
        Level name.
    config : dict
        VISSS settings.

    Returns
    -------
    list of str
    """
    out = [level]
    for other in statusLevels(config):
        if other in out:
            continue
        for camera in camerasForLevel(other, config):
            parents = tools.LEVEL_REGISTRY[other]["parents"](camera, config)
            if any(p.split("_", 1)[1] in out for p in parents):
                out.append(other)
                break
    order = statusLevels(config)
    return sorted(out, key=lambda l: order.index(l) if l in order else -1)


def readKnownIssues(config):
    """
    Read the accepted-unfixable problems of a deployment.

    The file ``<settings name>.knownIssues.yaml`` next to the settings file
    holds a list of entries::

        - days: 20251201-20251205   # YYYYMMDD, YYYYMMDD-YYYYMMDD or a list
          levels: [level1match]     # optional, default: all levels
          camera: leader            # optional, default: both
          reason: camera blocked by snow

    Parameters
    ----------
    config : dict
        VISSS settings (``filename`` is used to find the file).

    Returns
    -------
    list of dict
        Entries with ``days`` expanded to a set of ``YYYYMMDD`` strings.
    """
    import yaml

    fname = knownIssuesFile(config)
    if fname is None or not os.path.isfile(fname):
        return []
    with open(fname) as f:
        return parseKnownIssues(yaml.safe_load(f))


def parseKnownIssues(entries):
    """
    Check and expand the entries of a knownIssues file.

    Parameters
    ----------
    entries : list of dict or None
        Content of the file, see :func:`readKnownIssues`.

    Returns
    -------
    list of dict

    Raises
    ------
    ValueError
        If the content does not follow the format.
    """
    entries = entries or []
    if not isinstance(entries, list):
        raise ValueError("knownIssues must be a list of entries")
    out = []
    for e in entries:
        if not isinstance(e, dict) or "days" not in e:
            raise ValueError(f"entry without days: {e!r}")
        unknown = set(e) - {"days", "levels", "camera", "reason"}
        if unknown:
            raise ValueError(f"unknown keys {sorted(unknown)} in {e!r}")
        if e.get("camera") not in [None, "leader", "follower"]:
            raise ValueError(f"camera must be leader or follower: {e!r}")
        if e.get("levels") is not None and not isinstance(e["levels"], list):
            raise ValueError(f"levels must be a list: {e!r}")
        days = e["days"]
        if not isinstance(days, list):
            days = [days]
        expanded = set()
        for d in days:
            d = str(d)
            if not re.fullmatch(r"[0-9]{8}(-[0-9]{8})?", d):
                raise ValueError(f"days must be YYYYMMDD or YYYYMMDD-YYYYMMDD: {d}")
            if "-" in d:
                start, end = d.split("-")
                for dd in np.arange(
                    np.datetime64(f"{start[:4]}-{start[4:6]}-{start[6:8]}"),
                    np.datetime64(f"{end[:4]}-{end[4:6]}-{end[6:8]}")
                    + np.timedelta64(1, "D"),
                ):
                    expanded.add(str(dd).replace("-", ""))
            else:
                expanded.add(d)
        out.append(
            dict(
                days=expanded,
                levels=e.get("levels"),
                camera=e.get("camera"),
                reason=e.get("reason", ""),
            )
        )
    return out


def knownIssuesFile(config):
    """Path of the knownIssues file belonging to a settings file, or None."""
    fname = config.get("filename") if hasattr(config, "get") else None
    if not fname:
        return None
    base = os.path.splitext(os.path.abspath(fname))[0]
    return f"{base}.knownIssues.yaml"


def _matchKnownIssue(knownIssues, day, level, camera):
    for e in knownIssues:
        if day not in e["days"]:
            continue
        if e["levels"] is not None and level not in e["levels"]:
            continue
        if e["camera"] is not None and e["camera"] != camera:
            continue
        return e["reason"]
    return None


def _brokenGist(path):
    """Last line of a .broken.txt sentinel (usually the exception)."""
    try:
        with open(path) as f:
            lines = [l.strip() for l in f.read().splitlines() if l.strip()]
    except OSError as e:
        return f"<unreadable: {e}>"
    return lines[-1] if lines else "<empty>"


def _isLive(config):
    return str(config.end) == "today"


def classify(nReal, nNoData, nBroken, nMissing, upToDate, waiting=False, accepted=None):
    """
    State of one day/level/camera from file counts.

    Parameters
    ----------
    nReal, nNoData, nBroken, nMissing : int
        Number of real output files, ``.nodata`` and ``.broken.txt``
        sentinels, and missing files.
    upToDate : bool
        Whether the files are up to date with their parents and the parents
        are complete.
    waiting : bool, optional
        True for the last days of a live deployment.
    accepted : str, optional
        Reason if the day is listed as accepted-unfixable.

    Returns
    -------
    str
        One of :data:`STATES`.
    """
    if nBroken > 0:
        state = "broken"
    elif nMissing > 0:
        state = "partial" if (nReal + nNoData) > 0 else "missing"
    elif nReal == 0 and nNoData > 0:
        state = "nodata"
    elif nReal == 0:
        state = "noinput"
    elif not upToDate:
        state = "outdated"
    else:
        state = "complete"
    if state in ["partial", "missing"] and waiting:
        state = "waiting"
    if state in PROBLEM_STATES and accepted is not None:
        state = "accepted"
    return state


def dayStatus(config, day, levels=None, fileQueue=None, knownIssues=None, lagDays=2):
    """
    Status of all levels and cameras for one day.

    Parameters
    ----------
    config : dict or str
        VISSS settings.
    day : str
        ``YYYYMMDD``.
    levels : list of str, optional
        Default :func:`statusLevels`.
    fileQueue : str, optional
        Task queue directory required by DataProduct (nothing is queued). A
        temporary one is used if None.
    knownIssues : list, optional
        Result of :func:`readKnownIssues`; read from disk if None.
    lagDays : int, optional
        For live deployments (``end: today``), missing files of the last
        ``lagDays`` days count as "waiting" (default 2).

    Returns
    -------
    list of dict
        One row per level and camera with ``day``, ``level``, ``camera``,
        ``state``, ``nFiles``, ``nReal``, ``nNoData``, ``nBroken``,
        ``nMissing``, ``newest`` (POSIX time or None), ``reason``.
    """
    from .products import DataProduct

    config = tools.readSettings(config)
    if levels is None:
        levels = statusLevels(config)
    if knownIssues is None:
        knownIssues = readKnownIssues(config)

    tmpQueue = None
    if fileQueue is None:
        tmpQueue = tempfile.mkdtemp(prefix="visss_status_")
        fileQueue = tmpQueue

    today = datetime.datetime.now(datetime.timezone.utc).date()
    dayDate = datetime.datetime.strptime(day, "%Y%m%d").date()
    waiting = _isLive(config) and (today - dayDate).days < lagDays

    rows = []
    products = tools.DictNoDefault({})
    try:
        for level in levels:
            for camera in camerasForLevel(level, config):
                key = f"{camera}_{level}"
                if key not in products:
                    dp = DataProduct(
                        level,
                        day,
                        config,
                        fileQueue,
                        camera,
                        childrensRelatives=products,
                    )
                    products[key] = dp
                    products.update(dp.parents)
                dp = products[key]
                rows.append(_productRow(dp, day, level, camera, waiting, knownIssues))
    finally:
        if tmpQueue is not None:
            shutil.rmtree(tmpQueue, ignore_errors=True)
    _inheritOutdated(rows, config)
    return rows


def _inheritOutdated(rows, config):
    """
    Mark complete products outdated if a parent is outdated.

    ``DataProduct.allComplete`` only compares a product with its direct
    parents, so level2track looks up to date when it is newer than
    level1track even if level1track itself is older than level1match. A
    product built from an outdated parent will be rebuilt once the parent
    is, so it is outdated too. Rows are in processing order, so the state
    passes down the whole chain in one sweep. Parents not in ``rows`` (e.g.
    levels left out of the scan) are ignored.
    """
    byKey = {f"{r['camera']}_{r['level']}": r for r in rows}
    for r in rows:
        if r["state"] != "complete":
            continue
        parents = tools.LEVEL_REGISTRY[r["level"]]["parents"](r["camera"], config)
        stale = [p for p in parents if p in byKey and byKey[p]["state"] == "outdated"]
        if stale:
            r["state"] = "outdated"
            r["reason"] = "parent outdated: " + ", ".join(
                p.split("_", 1)[1] + " " + p.split("_", 1)[0] for p in stale
            )
    return rows


def _productRow(dp, day, level, camera, waiting, knownIssues):
    broken = dp.listBroken()
    nodata = dp.listNoData()
    real = dp.listFiles()
    nMissing = max(dp.fn.nMissing(level), 0)
    reason = ""
    if broken:
        reason = " | ".join(_brokenGist(b) for b in broken[:3])
        if len(broken) > 3:
            reason += f" | ... ({len(broken)} broken)"

    nReal = len(real)
    if nReal > 0 and nMissing == 0 and not broken:
        if level == "metaFrames":
            # known false positive of the metaFrames staleness check
            upToDate = True
        else:
            upToDate = bool(dp.allComplete)
    else:
        upToDate = True

    if nReal + len(nodata) + len(broken) == 0 and dp.fn.nL0 == 0:
        # no input data for this camera and day: nothing to produce
        nMissing = 0

    accepted = _matchKnownIssue(knownIssues, day, level, camera)
    if accepted is None:
        isBad, badReason = tools.isBadPeriod(day, dp.config, product=level)
        if isBad:
            accepted = str(badReason)
    state = classify(
        nReal, len(nodata), len(broken), nMissing, upToDate, waiting, accepted
    )
    if state == "accepted":
        reason = f"{accepted} {reason}".strip()
    elif state == "nodata" and nodata:
        reason = _brokenGist(nodata[0])

    newest = None
    if nReal > 0:
        newest = float(max(os.path.getmtime(f) for f in real))
    return dict(
        day=day,
        level=level,
        camera=camera,
        state=state,
        nFiles=nReal + len(nodata) + len(broken),
        nReal=nReal,
        nNoData=len(nodata),
        nBroken=len(broken),
        nMissing=nMissing,
        newest=newest,
        reason=reason,
    )


#: at most this many frames per hour are keep-alive frames only: the
#: acquisition writes one frame every 10 s (360 per hour) even when nothing
#: triggers recording
KEEPALIVE_FRAMES_PER_HOUR = 400

_L0_TIME_RE = re.compile(r"_(\d{8}-\d{6})(?:_\d+)?\.[a-z]+$")


def _countFrames(paths: list[str]) -> int:
    """Number of frames in metaFrames files, read from the file headers."""
    import netCDF4

    n = 0
    for path in paths:
        with netCDF4.Dataset(path) as nc:
            n += len(nc.dimensions["capture_time"])
    return n


def _l0Gaps(
    starts: list[datetime.datetime], day: str, interval: float, dayIsOver: bool
) -> list[str]:
    """Periods of a day without level0 files, as ``HH:MM-HH:MM``."""
    dayStart = datetime.datetime.strptime(day, "%Y%m%d")
    step = datetime.timedelta(seconds=interval)
    edges = [dayStart - step] + sorted(starts)
    if dayIsOver:
        edges.append(dayStart + datetime.timedelta(days=1))
    gaps = []
    for a, b in zip(edges[:-1], edges[1:]):
        if b - a > 1.5 * step:
            end = "24:00" if b.date() > dayStart.date() else f"{b:%H:%M}"
            gaps.append(f"{max(a + step, dayStart):%H:%M}-{end}")
    return gaps


def _l0Events(paths: list[str]) -> list[str]:
    """Events of the metaEvents file other than a new file, as ``HH:MM event``."""
    import xarray as xr

    out = []
    for path in paths:
        with xr.open_dataset(path) as ds:
            if "event" not in ds:
                continue
            for t, e in zip(ds.file_starttime.values, ds.event.values):
                e = str(e)
                if e != "newfile":
                    out.append(f"{np.datetime64(t, 'm').item():%H:%M} {e}")
    return out


def level0Summary(config: Any, day: str) -> list[dict[str, Any]]:
    """
    What the cameras recorded on one day, to tell why products have no data.

    Per camera: the number of level0 files (txt, video, jpg), the video
    volume, the number of recorded frames (from the metaFrames file headers),
    periods without files, acquisition events (e.g. restarts, from
    metaEvents) and a short assessment. A camera that writes only its
    keep-alive frames (one every 10 s) triggered on nothing, so level1detect
    rightly has no data: no precipitation, or the detection threshold was
    not reached.

    Parameters
    ----------
    config : dict or str
        VISSS settings.
    day : str
        ``YYYYMMDD``.

    Returns
    -------
    list of dict
        One dict per camera with ``camera``, ``nTxt``, ``nVideo``, ``nJpg``,
        ``videoBytes``, ``nFrames`` (None without metaFrames),
        ``framesPerHour`` (None without metaFrames), ``gaps``, ``events``
        and ``hint``.
    """
    config = tools.readSettings(config)
    interval = float(config.newFileInt)
    today = datetime.datetime.now(datetime.timezone.utc).date()
    dayIsOver = datetime.datetime.strptime(day, "%Y%m%d").date() < today
    out = []
    for camera in ["leader", "follower"]:
        ff = files.FindFiles(day, camera, config)
        txt = ff.listFiles("level0txt")
        videos = ff.listFiles("level0")
        jpgs = ff.listFiles("level0jpg")
        videoBytes = sum(os.path.getsize(f) for f in videos)
        starts = []
        for f in txt:
            m = _L0_TIME_RE.search(f)
            if m:
                starts.append(datetime.datetime.strptime(m.group(1), "%Y%m%d-%H%M%S"))
        metaFrames = ff.listFiles("metaFrames")
        nFrames = framesPerHour = None
        try:
            if metaFrames:
                nFrames = _countFrames(metaFrames)
                framesPerHour = nFrames / (len(metaFrames) * interval / 3600)
        except Exception as e:  # noqa: BLE001 - show what we have
            log.warning(f"cannot read metaFrames of {camera} {day}: {e}")
        try:
            events = _l0Events(ff.listFiles("metaEvents"))
        except Exception as e:  # noqa: BLE001
            log.warning(f"cannot read metaEvents of {camera} {day}: {e}")
            events = []

        hints = []
        if not txt:
            hints.append("no level0 files: camera off or data not transferred yet")
        else:
            if len(videos) < len(txt):
                hints.append(f"{len(txt) - len(videos)} video file(s) missing")
            if nFrames is None:
                hints.append("no metaFrames yet, cannot count frames")
            elif framesPerHour is not None and (
                framesPerHour <= KEEPALIVE_FRAMES_PER_HOUR
            ):
                hints.append(
                    "only keep-alive frames (one every 10 s): (almost) nothing "
                    "triggered recording, so there are no particles to detect. "
                    "No precipitation, "
                    "or check the snapshots for a blocked or dark window"
                )
        out.append(
            dict(
                camera=camera,
                nTxt=len(txt),
                nVideo=len(videos),
                nJpg=len(jpgs),
                videoBytes=videoBytes,
                nFrames=nFrames,
                framesPerHour=framesPerHour,
                gaps=_l0Gaps(starts, day, interval, dayIsOver) if txt else [],
                events=events,
                hint="; ".join(hints),
            )
        )
    return out


def days(config, case):
    """List of ``YYYYMMDD`` days of a case, see :func:`tools.getDateRange`."""
    config = tools.readSettings(config)
    return [
        d.strftime("%Y%m%d")
        for d in tools.getDateRange(case, config, endYesterday=False)
    ]


def scan(settings, case, levels=None, store=None, deployment=None):
    """
    Status of a range of days.

    Parameters
    ----------
    settings : str or dict
        VISSS settings.
    case : str or int
        Days, see :func:`tools.getCaseRange`.
    levels : list of str, optional
        Default :func:`statusLevels`.
    store : StatusStore, optional
        If given, the rows are written to this snapshot.
    deployment : str, optional
        Name used in the snapshot; default the settings file name without
        extension.

    Returns
    -------
    pandas.DataFrame
        One row per day, level and camera, see :func:`dayStatus`.
    """
    import pandas as pd

    config = tools.readSettings(settings)
    knownIssues = readKnownIssues(config)
    tmpQueue = tempfile.mkdtemp(prefix="visss_status_")
    rows = []
    try:
        for day in days(config, case):
            rows += dayStatus(
                config,
                day,
                levels=levels,
                fileQueue=tmpQueue,
                knownIssues=knownIssues,
            )
    finally:
        shutil.rmtree(tmpQueue, ignore_errors=True)
    df = pd.DataFrame(rows)
    if store is not None:
        store.write(deploymentName(config, deployment), df)
    return df


def deploymentName(config, deployment=None):
    """Name of a deployment: the settings file name without extension."""
    if deployment is not None:
        return deployment
    return os.path.splitext(os.path.basename(config.filename))[0]


def summary(df):
    """
    Number of days per level, camera and state.

    Parameters
    ----------
    df : pandas.DataFrame
        Result of :func:`scan`.

    Returns
    -------
    pandas.DataFrame
        Index (level, camera), one column per state that occurs.
    """
    if len(df) == 0:
        return df
    tab = df.groupby(["level", "camera", "state"]).size().unstack(fill_value=0)
    cols = [s for s in STATES if s in tab.columns]
    order = list(dict.fromkeys(df.level))
    tab = tab[cols].reindex(order, level="level")
    return tab


class StatusStore:
    """
    SQLite snapshot of the status table.

    The snapshot is a cache: it can be deleted and rebuilt with :func:`scan`.
    Keep it on a local disk (SQLite on network file systems is unreliable),
    and let only one process write it.

    Parameters
    ----------
    path : str
        SQLite file; created if missing.
    """

    _COLUMNS = [
        "day",
        "level",
        "camera",
        "state",
        "nFiles",
        "nReal",
        "nNoData",
        "nBroken",
        "nMissing",
        "newest",
        "reason",
    ]

    def __init__(self, path):
        self.path = path
        if os.path.dirname(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
        with self._connect() as con:
            con.execute("""CREATE TABLE IF NOT EXISTS status (
                    deployment TEXT, day TEXT, level TEXT, camera TEXT,
                    state TEXT, nFiles INTEGER, nReal INTEGER, nNoData INTEGER,
                    nBroken INTEGER, nMissing INTEGER, newest REAL,
                    reason TEXT, scanned REAL,
                    PRIMARY KEY (deployment, day, level, camera))""")

    def _connect(self):
        return sqlite3.connect(self.path, timeout=30)

    def write(self, deployment, df):
        """
        Replace the rows of the days in ``df`` (rows of :func:`scan`) for a
        deployment. Whole days are replaced, so levels no longer scanned
        (e.g. switched off in the settings) do not linger.
        """
        now = datetime.datetime.now(datetime.timezone.utc).timestamp()
        recs = [
            tuple([deployment] + [_plain(r[c]) for c in self._COLUMNS] + [now])
            for r in df.to_dict("records")
        ]
        days = sorted(set(df["day"])) if len(df) else []
        with self._connect() as con:
            con.executemany(
                "DELETE FROM status WHERE deployment = ? AND day = ?",
                [(deployment, d) for d in days],
            )
            con.executemany(
                f"INSERT OR REPLACE INTO status VALUES "
                f"({','.join(['?'] * (len(self._COLUMNS) + 2))})",
                recs,
            )

    def read(self, deployment, start=None, end=None):
        """
        Rows of a deployment, optionally limited to days ``start`` ... ``end``
        (``YYYYMMDD``, inclusive).

        Returns
        -------
        pandas.DataFrame
        """
        import pandas as pd

        sql = "SELECT * FROM status WHERE deployment = ?"
        args = [deployment]
        if start is not None:
            sql += " AND day >= ?"
            args.append(start)
        if end is not None:
            sql += " AND day <= ?"
            args.append(end)
        sql += " ORDER BY day"
        with self._connect() as con:
            return pd.read_sql_query(sql, con, params=args)

    def deployments(self):
        """Deployments in the snapshot with first/last day and last scan."""
        import pandas as pd

        with self._connect() as con:
            return pd.read_sql_query(
                "SELECT deployment, MIN(day) AS first, MAX(day) AS last, "
                "MAX(scanned) AS scanned FROM status GROUP BY deployment",
                con,
            )


def _plain(v):
    if v is None:
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return None if not np.isfinite(v) else float(v)
    return v
