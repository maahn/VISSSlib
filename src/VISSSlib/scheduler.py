"""
Scheduled processing: nightly pass, worker window and data sync state files.

One cron line runs :func:`tick` every few minutes. Each tick reads the
schedule (``<stateDir>/schedule.yaml``, edited in the UI) and decides whether
to

* start the nightly pass of each active deployment (:func:`runPass`, as a
  local job: metaRotation day after day, then the rest of the chain into the
  ``scheduled`` queue),
* start workers for the ``scheduled`` queue (only inside the time window, up
  to ``maxWorkers``), and stop them at the end of the window,
* run the cheap steps for a deployment after the data sync copied new data
  (its state files, ``syncStates``),
* refresh the status snapshot of a deployment after its pass, realtime or
  reprocess job ended, or after tasks queued by hand were processed
  (:func:`_statusAfterJobs`).

With ``dryRun: true`` (the default) nothing is processed, queued or started:
the pass only reports what it would do and the tick only logs its decisions.
Every decision goes to ``<stateDir>/scheduler.log``.

Workers stop leasing new tasks while a ``STOP`` file exists in the queue
directory (pause, end of the window); see :func:`tools.worker1`.
"""

import copy
import datetime
import glob
import json
import os
import re
import shlex
import subprocess
import sys
from typing import Any

from loguru import logger as log

from . import tools

WEEKDAYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]

SCHEDULE_DEFAULTS: dict[str, Any] = {
    # log decisions only; no pass processing, queueing or workers
    "dryRun": True,
    # times of the nightly pass (local time, HH:MM)
    "passTimes": ["18:00", "03:00"],
    # a pass slot is skipped if the scheduler notices it later than this
    "passGraceHours": 6,
    # days looked back by the pass, per deployment overridable
    "lookback": 30,
    # name -> {"lookback": int, "enabled": bool}
    "deployments": {},
    # in addition to the live deployments (end: today) / left out
    "allow": [],
    "deny": [],
    # workers may start only inside this window (local time); "days" are the
    # weekdays on which the window starts
    "window": {"start": "18:00", "end": "07:00", "days": list(WEEKDAYS)},
    # minutes between worker checks inside the window
    "checkEvery": 60,
    # minutes after a pass before the first worker check
    "startDelay": 15,
    "maxWorkers": 2,
    # outside the window, workers finish their task and stop leasing
    "stopAtWindowEnd": True,
    # no new workers, running workers stop leasing
    "paused": False,
    # deployment name -> state JSON files (or glob patterns) written by the
    # data sync (syncdata) after each run; a new finished run that copied
    # data (result ok, bytes > 0) starts the realtime steps (read only)
    "syncStates": {},
    # days handled after a data sync
    "realtimeDays": 3,
}

CRON_TAG = "# VISSS-UI"


# --------------------------------------------------------------------------
# schedule file
# --------------------------------------------------------------------------


def scheduleFile(uiSettings):
    return os.path.join(uiSettings["stateDir"], "schedule.yaml")


def loadSchedule(uiSettings):
    """Schedule with defaults for missing keys."""
    import yaml

    s = copy.deepcopy(SCHEDULE_DEFAULTS)
    path = scheduleFile(uiSettings)
    if os.path.isfile(path):
        with open(path) as f:
            user = yaml.safe_load(f) or {}
        window = user.pop("window", None) or {}
        user.pop("spoolDir", None)  # removed, replaced by syncStates
        s.update(user)
        s["window"].update(window)
    return s


def validateSchedule(s):
    """Raise ValueError if the schedule is not usable."""
    unknown = set(s) - set(SCHEDULE_DEFAULTS)
    if unknown:
        raise ValueError(f"unknown keys: {sorted(unknown)}")
    for t in s["passTimes"] + [s["window"]["start"], s["window"]["end"]]:
        if not re.fullmatch(r"([01][0-9]|2[0-3]):[0-5][0-9]", str(t)):
            raise ValueError(f"time must be HH:MM, not {t!r}")
    for d in s["window"]["days"]:
        if d not in WEEKDAYS:
            raise ValueError(f"weekday must be one of {WEEKDAYS}, not {d!r}")
    for k in ["lookback", "checkEvery", "startDelay", "maxWorkers", "realtimeDays"]:
        if not isinstance(s[k], int) or s[k] < 0:
            raise ValueError(f"{k} must be a non-negative integer")
    for k in ["dryRun", "stopAtWindowEnd", "paused"]:
        if not isinstance(s[k], bool):
            raise ValueError(f"{k} must be true or false")
    sync = s["syncStates"]
    if not isinstance(sync, dict) or not all(
        isinstance(k, str)
        and isinstance(v, list)
        and all(isinstance(f, str) and os.path.isabs(f) for f in v)
        for k, v in sync.items()
    ):
        raise ValueError(
            "syncStates must map deployment names to lists of absolute paths"
        )


def saveSchedule(uiSettings, s):
    """Validate and write the schedule; the previous version is kept."""
    import yaml

    validateSchedule(s)
    path = scheduleFile(uiSettings)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.isfile(path):
        backups = os.path.join(uiSettings["stateDir"], "backups")
        os.makedirs(backups, exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        os.replace(path, os.path.join(backups, f"schedule-{stamp}.yaml"))
        old = sorted(glob.glob(os.path.join(backups, "schedule-*.yaml")))
        for f in old[:-30]:
            os.remove(f)
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        yaml.safe_dump(s, f, sort_keys=False)
    os.replace(tmp, path)


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------


def _hm(t):
    h, m = str(t).split(":")
    return datetime.time(int(h), int(m))


def inWindow(schedule, now):
    """Whether ``now`` (datetime) lies in the worker window."""
    w = schedule["window"]
    start, end = _hm(w["start"]), _hm(w["end"])
    today = WEEKDAYS[now.weekday()]
    yesterday = WEEKDAYS[(now.weekday() - 1) % 7]
    t = now.time()
    if start <= end:
        return today in w["days"] and start <= t < end
    return (t >= start and today in w["days"]) or (t < end and yesterday in w["days"])


def activeDeployments(uiSettings, schedule):
    """
    Deployments handled by the schedule: live ones (``end: today``) plus
    ``allow``, minus ``deny`` and those disabled under ``deployments``.

    Returns
    -------
    dict
        Name -> settings file.
    """
    from .ui.settings import findConfigs

    out = {}
    for name, path in findConfigs(uiSettings).items():
        try:
            config = tools.readSettings(path)
        except Exception as e:  # noqa: BLE001 - skip broken configs
            log.warning(f"cannot read {path}: {e}")
            continue
        live = str(config.end) == "today"
        if (live or name in schedule["allow"]) and name not in schedule["deny"]:
            if schedule["deployments"].get(name, {}).get("enabled", True):
                out[name] = path
    return out


def lookbackOf(schedule, name):
    return int(
        schedule["deployments"].get(name, {}).get("lookback", schedule["lookback"])
    )


def stopFile(queue):
    return os.path.join(queue, "STOP")


def _levelOf(fOut):
    return os.path.basename(str(fOut)).split("_")[0]


# --------------------------------------------------------------------------
# the pass
# --------------------------------------------------------------------------


def runPass(settings, lookback, queue, dryRun=True, resultFile=None):
    """
    Nightly pass of one deployment.

    1. metaRotation of the last ``lookback`` days, day after day, here.
    2. The rest of the chain up to allDone into ``queue``, skipping up-to-date
       files and commands that are already queued.

    Workers are not started here; the tick does that inside the window.

    Parameters
    ----------
    settings : str
        Deployment settings file.
    lookback : int or str
        Days back, or a range ``YYYYMMDD-YYYYMMDD``.
    queue : str
        The ``scheduled`` task queue.
    dryRun : bool, optional
        Only report (default True): metaRotation is not run, nothing is
        queued.
    resultFile : str, optional
        JSON file for the result.

    Returns
    -------
    dict
        The result (see the JSON file).
    """
    import taskqueue

    from . import matching, products, reprocess

    settings = os.path.abspath(settings)
    config = tools.readSettings(settings)
    case = str(lookback)  # number of days or YYYYMMDD-YYYYMMDD
    started = datetime.datetime.now()
    res: dict[str, Any] = dict(
        settings=settings,
        lookback=lookback,
        dryRun=dryRun,
        started=started.isoformat(timespec="seconds"),
        metaRotationPending=0,
        metaRotation="skipped",
        commands=0,
        perLevel={},
        alreadyQueued=0,
        warnings=[],
    )
    os.makedirs(queue, exist_ok=True)

    if config.level1match.processL1match:
        pending = reprocess.generateCommands(
            "metaRotation", settings, case, queue, None, True, False
        )
        res["metaRotationPending"] = sum(len(v) for v in pending.values())
        if res["metaRotationPending"] and not dryRun:
            try:
                matching.createMetaRotation(case, settings, skipExisting=True)
                res["metaRotation"] = "done"
            except Exception as e:  # noqa: BLE001 - report, never auto-fix
                msg = str(e)
                res["metaRotation"] = f"failed: {msg[:500]}"
                if "48" in msg or "no previous" in msg.lower():
                    res["warnings"].append(
                        "metaRotation needs tools.copyLastMetaRotation; "
                        "confirm and run it by hand"
                    )
        elif res["metaRotationPending"]:
            res["metaRotation"] = "would run (dry run)"
            res["warnings"].append(
                "dry run: metaRotation was not run, so levels that depend on "
                "it are not counted yet"
            )

    prod = products.DataProductRange("allDone", case, settings, queue, "leader")
    cmds = tools._aggregate([dp.generateAllCommands(skipExisting=True) for dp in prod])
    cmds = [c for c in (cmds or []) if "createMetaRotation" not in str(c[0])]
    queued = {t["output"] for t in reprocess.queueTasks(queue)}
    new = [c for c in cmds if c[1] not in queued]
    res["alreadyQueued"] = len(cmds) - len(new)
    res["commands"] = len(new)
    for c in new:
        lvl = _levelOf(c[1])
        res["perLevel"][lvl] = res["perLevel"].get(lvl, 0) + 1
    if new and not dryRun:
        from functools import partial

        tq = taskqueue.TaskQueue(f"fq://{queue}")
        tq.insert([partial(tools.runCommandInQueue, c) for c in new])
    res["sample"] = [str(c[0])[:300] for c in new[:20]]
    res["finished"] = datetime.datetime.now().isoformat(timespec="seconds")
    if resultFile:
        os.makedirs(os.path.dirname(resultFile), exist_ok=True)
        with open(resultFile, "w") as f:
            json.dump(res, f, indent=1)
        old = sorted(glob.glob(os.path.join(os.path.dirname(resultFile), "*.json")))
        for f in old[:-200]:  # keep the newest 200 results
            os.remove(f)
    log.info(
        f"pass {os.path.basename(settings)}: metaRotation {res['metaRotation']} "
        f"({res['metaRotationPending']} pending), {res['commands']} command(s)"
        f"{' would be' if dryRun else ''} queued, {res['alreadyQueued']} already "
        f"queued"
    )
    return res


def passResultDir(uiSettings, name):
    return os.path.join(uiSettings["stateDir"], "passes", name)


def lastPassResult(uiSettings, name):
    files = sorted(glob.glob(os.path.join(passResultDir(uiSettings, name), "*.json")))
    if not files:
        return None
    with open(files[-1]) as f:
        return json.load(f)


def passArgv(uiSettings, name, path, schedule, now):
    result = os.path.join(passResultDir(uiSettings, name), f"{now:%Y%m%d-%H%M%S}.json")
    argv = [
        uiSettings["python"],
        "-m",
        "VISSSlib",
        "scheduler.pass",
        path,
        "--lookback",
        str(lookbackOf(schedule, name)),
        "--queue",
        uiSettings["queues"]["scheduled"],
        "--result",
        result,
    ]
    if schedule["dryRun"]:
        argv.append("--dry-run")
    return argv


def startPass(uiSettings, schedule, name, path, now, jobs):
    """Start the pass of one deployment as a local job (one at a time)."""
    if jobs.active(deployment=name, kind="pass"):
        return None
    return jobs.submit(
        f"pass {name}{' (dry run)' if schedule['dryRun'] else ''}",
        passArgv(uiSettings, name, path, schedule, now),
        deployment=name,
        kind="pass",
        executor="local",  # metaRotation runs inside, day after day
    )


# --------------------------------------------------------------------------
# the tick
# --------------------------------------------------------------------------


def _stateFile(uiSettings):
    return os.path.join(uiSettings["stateDir"], "scheduler_state.json")


def _loadState(uiSettings):
    try:
        with open(_stateFile(uiSettings)) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {"passes": {}, "sync": {}, "lastPass": None, "lastWorkerCheck": None}


def _saveState(uiSettings, state):
    tmp = _stateFile(uiSettings) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f, indent=1)
    os.replace(tmp, _stateFile(uiSettings))


def schedulerLog(uiSettings):
    return os.path.join(uiSettings["stateDir"], "scheduler.log")


def appendLog(uiSettings, lines, maxBytes=5_000_000):
    """Append to the scheduler log; at ``maxBytes`` it moves to ``.1``."""
    path = schedulerLog(uiSettings)
    try:
        if os.path.getsize(path) > maxBytes:
            os.replace(path, path + ".1")
    except OSError:
        pass
    with open(path, "a") as f:
        for line in lines:
            f.write(line + "\n")


def tailLog(uiSettings, nBytes=20000):
    """End of the scheduler log."""
    try:
        with open(schedulerLog(uiSettings), "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - nBytes))
            text = f.read().decode(errors="replace")
    except OSError:
        return ""
    return text.split("\n", 1)[1] if len(text) >= nBytes else text


def _readSyncState(path):
    """
    Time a sync run finished, if it copied data.

    Reads a state JSON file of the data sync. The content is untrusted: only
    ``finished`` (ISO time), ``result``, ``running`` and ``bytes`` are used.

    Returns
    -------
    str or None
        ``finished`` if the run is over, succeeded and copied data.
    """
    try:
        with open(path, errors="replace") as f:
            st = json.loads(f.read(100000))
        finished = str(st["finished"])
        datetime.datetime.fromisoformat(finished)
        if st.get("running") or st.get("result") != "ok":
            return None
        if not float(st.get("bytes") or 0) > 0:
            return None
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return None
    return finished


def _syncFinished(patterns):
    """Newest finished time (str) of the sync runs that copied data."""
    newest = None
    for pattern in patterns:
        for path in sorted(glob.glob(pattern)):
            t = _readSyncState(path)
            if t is None:
                continue
            if newest is None or datetime.datetime.fromisoformat(
                t
            ) > datetime.datetime.fromisoformat(newest):
                newest = t
    return newest


def _startRealtime(uiSettings, schedule, name, settingsFile, jobs):
    jobs.submit(
        f"realtime {name}",
        [
            uiSettings["python"],
            "-m",
            "VISSSlib",
            "products.processRealtime",
            settingsFile,
            str(schedule["realtimeDays"]),
            "--skip-existing",
        ],
        deployment=name,
        kind="realtime",
        executor="local",
    )


#: job kinds after which the status of their deployment is scanned
STATUS_AFTER = ("pass", "realtime", "reprocess")

#: days (YYYYMMDD) in a queued command; the S... serial numbers have 7 digits
_DAY_RE = re.compile(r"(?<!\d)(20\d{6})(?!\d)")
#: settings file of a queued command (python -m VISSSlib <command> <settings>)
_SETTINGS_RE = re.compile(r"-m VISSSlib \S+ (\S+\.ya?ml)")


def statusArgv(uiSettings, path, case):
    """Command of a status scan of ``case`` (days or YYYYMMDD[-YYYYMMDD])."""
    return [
        uiSettings["python"],
        "-m",
        "VISSSlib",
        "status",
        path,
        str(case),
        "--db",
        uiSettings["statusDb"],
    ]


def _caseBounds(path, case):
    """First and last day (YYYYMMDD) of a case, clipped to the deployment."""
    from . import status

    days = status.days(path, case)
    if not days:
        return None
    first, last = min(days), max(days)
    try:
        allDays = status.days(path, 0)
    except Exception:  # noqa: BLE001 - keep the unclipped range
        allDays = []
    if allDays:
        first, last = max(first, allDays[0]), min(last, allDays[-1])
    if first > last:
        return None
    return first, last


def _addPending(pending, name, bounds, queues=(), windowOk=False):
    """Merge a range of days into the pending scan of a deployment."""
    if bounds is None:
        return
    p = pending.get(name)
    if p is None:
        pending[name] = {
            "start": bounds[0],
            "end": bounds[1],
            "queues": sorted(set(queues)),
            "windowOk": windowOk,
            "sawWindow": False,
        }
        return
    p["start"] = min(p["start"], bounds[0])
    p["end"] = max(p["end"], bounds[1])
    p["queues"] = sorted(set(p["queues"]) | set(queues))
    p["windowOk"] = p["windowOk"] and windowOk


def _queuedDays(uiSettings, state, pending):
    """
    Days of the tasks waiting in the task queues, e.g. after a submit by hand.

    Only task files newer than the last look are read. Their deployment is
    found by the settings file of the command. The days are scanned once that
    queue is drained.
    """
    from .ui.settings import findConfigs

    byPath = {}
    for name, path in findConfigs(uiSettings).items():
        byPath[os.path.realpath(path)] = name
    looked = state.setdefault("queueLooked", {})
    for qname, queue in uiSettings["queues"].items():
        last = looked.get(queue, 0)
        now = datetime.datetime.now().timestamp()
        found = {}
        for f in glob.glob(os.path.join(queue, "queue", "*.json")):
            try:
                if os.path.getmtime(f) < last - 60:
                    continue
                with open(f) as fh:
                    task = json.load(fh)
                cmd = task["payload"][1][0][0]
            except (OSError, ValueError, KeyError, IndexError, TypeError):
                continue
            m = _SETTINGS_RE.search(cmd)
            if not m:
                continue
            name = byPath.get(os.path.realpath(m.group(1)))
            days = _DAY_RE.findall(cmd.split(m.group(1), 1)[1])
            if name is None or not days:
                continue
            lo, hi = found.get(name, (min(days), max(days)))
            found[name] = (min(lo, min(days)), max(hi, max(days)))
        looked[queue] = now
        for name, bounds in found.items():
            _addPending(
                pending, name, bounds, queues=[queue], windowOk=qname == "scheduled"
            )


def _statusAfterJobs(uiSettings, schedule, state, deployments, jobs, queue, now):
    """
    Scan the status of a deployment after its data changed.

    A scan is queued for the days of

    * a finished realtime job (scanned at the next tick; it processes
      directly), ``realtimeDays``,
    * a finished reprocess job of the UI (it drains its queue itself), its
      days,
    * a finished pass, ``lookback``, once the ``scheduled`` queue is drained,
    * tasks waiting in a task queue (e.g. ``products.submitAll`` by hand),
      once that queue is drained.

    A scan waiting for the ``scheduled`` queue only also starts when the
    worker window closes after it was open (nothing changes until the next
    night). Ranges of one deployment are merged. Dry run jobs change nothing
    and are not followed by a scan. Scans are read only, so they also run
    when the schedule is in dry run.

    The ids of finished jobs already handled are kept in ``state`` (only the
    recent ones); pending scans in ``state["statusPending"]``.

    Returns
    -------
    list of str
        Decisions for the scheduler log.
    """
    from . import reprocess
    from .ui.jobs import FINAL
    from .ui.settings import findConfigs

    finished = [
        j
        for j in jobs.list(200)
        if j.get("kind") in STATUS_AFTER and j.get("state") in FINAL
    ]
    # key renamed when reprocess jobs were added: no scans for old ones
    state.pop("statusSeen", None)
    seen = state.get("statusSeenJobs")
    state["statusSeenJobs"] = [j["id"] for j in finished]
    pending = state.setdefault("statusPending", {})
    for name in list(pending):
        if "start" not in pending[name]:
            del pending[name]  # older format
    allPaths = None
    msgs = []
    if seen is not None:
        seen = set(seen)
        for j in finished:
            name = j.get("deployment")
            if j["id"] in seen or "--dry-run" in j["argv"]:
                continue
            kind = j["kind"]
            if kind == "reprocess":
                if allPaths is None:
                    allPaths = findConfigs(uiSettings)
                if name not in allPaths or len(j["argv"]) < 6:
                    continue
                path, case = allPaths[name], j["argv"][5]
            elif name in deployments:
                path = deployments[name]
                n = (
                    lookbackOf(schedule, name)
                    if kind == "pass"
                    else schedule["realtimeDays"]
                )
                first = now.date() - datetime.timedelta(days=max(int(n), 1) - 1)
                case = f"{first:%Y%m%d}-{now.date():%Y%m%d}"
            else:
                continue
            try:
                bounds = _caseBounds(path, case)
            except Exception as e:  # noqa: BLE001 - a bad case skips the scan
                msgs.append(f"status {name}: cannot read days of {case}: {e}")
                continue
            if kind == "pass":
                _addPending(pending, name, bounds, queues=[queue], windowOk=True)
            else:
                _addPending(pending, name, bounds)
    _queuedDays(uiSettings, state, pending)

    window = inWindow(schedule, now)
    drained = {}
    for name in list(pending):
        p = pending[name]
        if allPaths is None:
            allPaths = findConfigs(uiSettings)
        if name not in allPaths:
            del pending[name]
            continue
        if window:
            p["sawWindow"] = True
        for q in p["queues"]:
            if q not in drained:
                drained[q] = (
                    reprocess.queueDepth(q) == 0 and reprocess.processingCount(q) == 0
                )
        ready = all(drained[q] for q in p["queues"])
        ready = ready or (
            p["windowOk"] and p["sawWindow"] and not window and p["queues"] == [queue]
        )
        if not ready:
            continue
        busy = [
            j
            for j in jobs.active(deployment=name)
            if j.get("kind") in STATUS_AFTER + ("status",)
        ]
        if busy:
            continue  # after the running job / scan
        case = p["start"] if p["start"] == p["end"] else f"{p['start']}-{p['end']}"
        jobs.submit(
            f"status {name} {case}",
            statusArgv(uiSettings, allPaths[name], case),
            deployment=name,
            kind="status",
            executor="local",  # status scans only read files
        )
        del pending[name]
        msgs.append(f"status {name}: scanning {case}")
    return msgs


def tick(uiSettings, now=None, jobs=None):
    """
    One scheduler round; see the module documentation.

    Parameters
    ----------
    uiSettings : dict
        UI settings (:func:`VISSSlib.ui.settings.load`); needs the queue
        ``scheduled``.
    now : datetime, optional
        For tests.
    jobs : JobManager, optional
        Default: a JobManager of ``uiSettings``.

    Returns
    -------
    list of str
        The decisions of this round (also appended to the scheduler log).
    """
    from . import reprocess
    from .ui.jobs import JobManager

    now = now or datetime.datetime.now()
    jobs = jobs or JobManager(uiSettings)
    schedule = loadSchedule(uiSettings)
    state = _loadState(uiSettings)
    queue = uiSettings["queues"]["scheduled"]
    os.makedirs(os.path.join(queue, "queue"), exist_ok=True)
    dry = schedule["dryRun"]
    tag = " [dry run]" if dry else ""
    msgs = []
    deployments = activeDeployments(uiSettings, schedule)

    # 1. nightly passes
    for slot in schedule["passTimes"]:
        slotTime = datetime.datetime.combine(now.date(), _hm(slot))
        if now < slotTime:
            slotTime -= datetime.timedelta(days=1)
        key = f"{slot}"
        last = state["passes"].get(key)
        if last == slotTime.isoformat():
            continue
        if now - slotTime > datetime.timedelta(hours=schedule["passGraceHours"]):
            state["passes"][key] = slotTime.isoformat()
            continue
        if last is None and now - slotTime > datetime.timedelta(minutes=30):
            # first tick ever: do not fire a slot that passed long ago
            state["passes"][key] = slotTime.isoformat()
            continue
        state["passes"][key] = slotTime.isoformat()
        started = []
        for name, path in deployments.items():
            job = startPass(uiSettings, schedule, name, path, now, jobs)
            started.append(name if job else f"{name} (still running)")
        state["lastPass"] = now.isoformat()
        msgs.append(f"pass {slot}: started for {', '.join(started) or 'nobody'}{tag}")

    # 2. state files of the data sync
    syncState = state.setdefault("sync", {})
    for name, patterns in schedule["syncStates"].items():
        if name not in deployments:
            continue
        finished = _syncFinished(patterns)
        if finished is None or syncState.get(name) == finished:
            continue
        if jobs.active(deployment=name, kind="realtime"):
            # not marked as seen: retried at the next tick
            msgs.append(f"sync {name} {finished}: realtime steps still running")
            continue
        syncState[name] = finished
        if dry:
            msgs.append(f"sync {name} {finished}: would run realtime steps{tag}")
            continue
        _startRealtime(uiSettings, schedule, name, deployments[name], jobs)
        msgs.append(f"sync {name} {finished}: started realtime steps")

    # 3. status snapshot after finished jobs and drained queues
    msgs += _statusAfterJobs(uiSettings, schedule, state, deployments, jobs, queue, now)

    # 4. workers of the scheduled queue
    window = inWindow(schedule, now)
    wantStop = schedule["paused"] or (schedule["stopAtWindowEnd"] and not window)
    hasStop = os.path.exists(stopFile(queue))
    if wantStop != hasStop:
        what = "pause" if schedule["paused"] else "window end"
        if dry:
            msgs.append(
                f"would {'create' if wantStop else 'remove'} STOP ({what}){tag}"
            )
        elif wantStop:
            open(stopFile(queue), "w").write(f"{what} {now.isoformat()}\n")
            msgs.append(f"created STOP ({what}): workers stop leasing")
        else:
            os.remove(stopFile(queue))
            msgs.append("removed STOP: workers may lease again")

    last = state.get("lastWorkerCheck")
    lastPass = state.get("lastPass")
    due = last is None or (
        now - datetime.datetime.fromisoformat(last)
        >= datetime.timedelta(minutes=schedule["checkEvery"])
    )
    afterPass = lastPass is None or (
        now - datetime.datetime.fromisoformat(lastPass)
        >= datetime.timedelta(minutes=schedule["startDelay"])
    )
    if window and not schedule["paused"] and due and afterPass:
        state["lastWorkerCheck"] = now.isoformat()
        depth = reprocess.queueDepth(queue)
        workers = _workers(uiSettings, queue)
        running = workers.count()
        n = min(schedule["maxWorkers"] - running, depth)
        if depth == 0:
            msgs.append(f"workers: queue empty, {running} running")
        elif n <= 0:
            msgs.append(f"workers: {depth} tasks, {running} running (max)")
        elif dry:
            msgs.append(
                f"workers: {depth} tasks, {running} running, would start {n}{tag}"
            )
        else:
            workers.start(n)
            msgs.append(f"workers: {depth} tasks, {running} running, started {n}")

    _saveState(uiSettings, state)
    summary = (
        f"tick {now:%Y-%m-%d %H:%M}: {'in' if window else 'outside'} window"
        f"{', paused' if schedule['paused'] else ''}, "
        f"{len(deployments)} active deployment(s){tag}"
    )
    appendLog(uiSettings, [f"{now:%Y-%m-%d %H:%M:%S} {m}" for m in [summary] + msgs])
    return [summary] + msgs


def _workers(uiSettings, queue):
    from . import reprocess

    if uiSettings["mode"] == "slurm":
        sl = uiSettings["slurm"]
        return reprocess.SlurmWorkers(
            queue,
            partition=sl["partition"],
            cpusPerTask=sl["cpusPerTask"],
            nice=sl["nice"],
            timeLimit=sl["timeLimit"],
            extraArgs=sl["extraArgs"],
            python=uiSettings["python"],
        )
    return _DetachedLocalWorkers(uiSettings, queue)


class _DetachedLocalWorkers:
    """Local workers started as UI jobs, so they outlive the tick."""

    def __init__(self, uiSettings, queue):
        from .ui.jobs import JobManager

        self.uiSettings = uiSettings
        self.queue = queue
        self.jobs = JobManager(uiSettings)

    def count(self):
        from . import reprocess

        return len(reprocess.localWorkerPids(self.queue))

    def start(self, n):
        from . import reprocess

        for _ in range(n):
            argv = [self.uiSettings["python"], "-m", "VISSSlib", "worker", self.queue]
            if self.uiSettings["localJobs"]:
                argv += ["--n-jobs", str(self.uiSettings["localJobs"])]
            self.jobs.submit(
                f"worker {os.path.basename(self.queue)}",
                argv,
                kind="worker",
                executor="local",
                cwd=reprocess.processingDir(self.queue),
            )


# --------------------------------------------------------------------------
# cron
# --------------------------------------------------------------------------


def cronLines(uiSettings, everyMinutes=10):
    """
    The cron lines of the processing user: the scheduler tick and a watchdog
    that restarts the UI. Each carries :data:`CRON_TAG`.
    """
    if "_file" not in uiSettings:
        raise ValueError("cron lines need a UI settings file (--ui-settings)")
    py = shlex.quote(uiSettings["python"])
    ui = shlex.quote(uiSettings["_file"])
    state = uiSettings["stateDir"]
    # new files group-writable, also for the UI the watchdog starts and the
    # jobs it starts (cron's own umask is not under our control)
    um = f"umask {uiSettings['umask']}; " if uiSettings.get("umask") else ""
    tickLog = shlex.quote(os.path.join(state, "cron_tick.log"))
    uiLog = shlex.quote(os.path.join(state, "ui.log"))
    tick = (
        f"{um}{py} -m VISSSlib scheduler.tick --ui-settings {ui} " f">> {tickLog} 2>&1"
    )
    start = f"{um}nohup {py} -m VISSSlib ui --ui-settings {ui} >> {uiLog} 2>&1 &"
    group = uiSettings.get("group")
    if group:
        # primary group of the tick, the UI and everything they start
        tick = f"sg {shlex.quote(group)} -c {shlex.quote(tick)}"
        start = f"sg {shlex.quote(group)} -c {shlex.quote(start)}"
    else:
        start = f"({start})"
    # cron runs the whole line with sh -c, so that shell's command line also
    # holds "VISSSlib ui --ui-settings <file>" (in the pattern and in the
    # start command); unanchored, pgrep finds the shell and the UI is never
    # started. The UI's own command line starts with its python, the shell's
    # with "sh".
    pattern = shlex.quote(
        f"^[^ ]*python[^ ]* -m VISSSlib ui --ui-settings {uiSettings['_file']}"
    )
    return [
        f"*/{everyMinutes} * * * * {tick} {CRON_TAG} tick",
        f"*/{everyMinutes} * * * * pgrep -f {pattern} >/dev/null || {start} "
        f"{CRON_TAG} watchdog",
    ]


def currentCron():
    """Lines of the current user's crontab ([] if there is none)."""
    try:
        res = subprocess.run(["crontab", "-l"], capture_output=True, text=True)
    except FileNotFoundError:
        raise ValueError("the crontab command is not available on this computer")
    if res.returncode != 0:
        return []
    return res.stdout.splitlines()


def installCron(uiSettings):
    """Replace the tagged lines in the user's crontab by :func:`cronLines`."""
    lines = [l for l in currentCron() if CRON_TAG not in l] + cronLines(uiSettings)
    subprocess.run(
        ["crontab", "-"], input="\n".join(lines) + "\n", text=True, check=True
    )
    return lines


def removeCron():
    """Remove the tagged lines from the user's crontab."""
    lines = [l for l in currentCron() if CRON_TAG not in l]
    subprocess.run(
        ["crontab", "-"], input="\n".join(lines) + "\n", text=True, check=True
    )
    return lines


def main(args):
    """CLI: scheduler.tick and scheduler.pass."""
    if args.command == "scheduler.tick":
        from .ui import settings as uiSettingsModule

        ui = uiSettingsModule.load(args.ui_settings)
        now = datetime.datetime.fromisoformat(args.now) if args.now else None
        for m in tick(ui, now=now):
            print(m)
    elif args.command == "scheduler.pass":
        res = runPass(
            args.settings,
            args.lookback,
            args.queue,
            dryRun=args.dry_run,
            resultFile=args.result,
        )
        print(json.dumps({k: v for k, v in res.items() if k != "sample"}, indent=1))
        if res["metaRotation"].startswith("failed"):
            sys.exit(1)
