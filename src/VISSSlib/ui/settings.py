"""Settings of the UI (not of a deployment), read from a YAML file."""

import copy
import fnmatch
import glob
import os
import re
import sys
from typing import Any

DEFAULTS: dict[str, Any] = {
    # "local": jobs run as local processes; "slurm": jobs are sent to sbatch
    "mode": "local",
    # state (job records, logs, status snapshot, login); keep on a local disk
    "stateDir": "~/.local/state/visss",
    # status snapshot (SQLite); default <stateDir>/status.sqlite. SQLite is
    # unreliable on network file systems: if stateDir is on NFS, put it on a
    # local disk. It can be thrown away and rebuilt ("Refresh all").
    "statusDb": None,
    "host": "127.0.0.1",
    "port": 8094,
    # shared password login; set it with python -m VISSSlib ui --set-password
    "auth": False,
    # HTTPS: PEM certificate (with chain) and key; both or neither
    "sslCert": None,
    "sslKey": None,
    # deployment settings files or glob patterns
    "configs": [],
    # file name patterns to leave out
    "exclude": ["*_sphereCalibration_*", "*_vTEST*", "*.knownIssues.yaml"],
    # interpreter for jobs; default: the one running the UI
    "python": None,
    # days scanned by "refresh status"
    "statusDays": 30,
    # nice value for local jobs
    "localNice": 10,
    # umask of all jobs and of the cron lines, so that new files are group
    # writable (quote it: an unquoted 002 is read as a number by YAML)
    "umask": "002",
    # group of all new files: the cron lines run the tick and the UI with
    # ``sg <group>``, so the UI, its jobs and SLURM jobs have it as primary
    # group (also for files moved in from a temporary directory, which keep
    # their group). None: the user's primary group
    "group": None,
    # task queues; must be on a file system the workers see (SLURM: shared).
    # default: <stateDir>/queues/<name>
    "queues": {"reprocess": None, "scheduled": None},
    # workers kept running while a reprocess job drains its queue
    "workers": 2,
    # processes per local worker (default: half the CPUs)
    "localJobs": None,
    "slurm": {
        "partition": None,
        "cpusPerTask": 1,
        "nice": None,
        "timeLimit": None,
        "extraArgs": [],
    },
}


def load(path=None, **overrides):
    """
    Read UI settings.

    Parameters
    ----------
    path : str, optional
        YAML file; values not given there keep their defaults.
    **overrides
        Values that replace those of the file (e.g. from the command line);
        None values are ignored.

    Returns
    -------
    dict
    """
    import yaml

    s = copy.deepcopy(DEFAULTS)
    if path is not None:
        with open(path) as f:
            user = yaml.safe_load(f) or {}
        unknown = set(user) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"unknown UI settings: {sorted(unknown)}")
        slurm = user.pop("slurm", None) or {}
        queues = user.pop("queues", None) or {}
        s.update(user)
        s["slurm"].update(slurm)
        s["queues"].update(queues)
        s["_file"] = os.path.abspath(path)
    for k, v in overrides.items():
        if v is not None:
            s[k] = v
    if s["mode"] not in ["local", "slurm"]:
        raise ValueError(f"mode must be local or slurm, not {s['mode']}")
    if s["umask"] in (None, ""):
        s["umask"] = ""
    else:
        if isinstance(s["umask"], int):  # unquoted 002 in YAML: octal number
            s["umask"] = format(s["umask"], "03o")
        if not re.fullmatch(r"[0-7]{3,4}", str(s["umask"])):
            raise ValueError(f"umask must be octal like '002', not {s['umask']!r}")
        s["umask"] = str(s["umask"])
    if isinstance(s["configs"], str):
        s["configs"] = [s["configs"]]
    stateDir = os.path.expanduser(s["stateDir"])
    if not os.path.isabs(stateDir) and "_file" in s:
        stateDir = os.path.join(os.path.dirname(s["_file"]), stateDir)
    s["stateDir"] = os.path.abspath(stateDir)
    if s["statusDb"] is None:
        s["statusDb"] = os.path.join(s["stateDir"], "status.sqlite")
    for name, q in s["queues"].items():
        if q is None:
            q = os.path.join(s["stateDir"], "queues", name)
        q = os.path.expanduser(q)
        if not os.path.isabs(q) and "_file" in s:
            q = os.path.join(os.path.dirname(s["_file"]), q)
        s["queues"][name] = os.path.abspath(q)
    for k in ["sslCert", "sslKey", "statusDb"]:
        if s[k] is not None:
            f = os.path.expanduser(s[k])
            if not os.path.isabs(f) and "_file" in s:
                f = os.path.join(os.path.dirname(s["_file"]), f)
            s[k] = os.path.abspath(f)
    if (s["sslCert"] is None) != (s["sslKey"] is None):
        raise ValueError("sslCert and sslKey must be given together")
    if s["python"] is None:
        s["python"] = sys.executable
    return s


def findConfigs(uiSettings):
    """
    Deployment settings files named by ``configs``.

    Returns
    -------
    dict
        Deployment name (file name without extension) -> absolute path.
    """
    out = {}
    base = os.path.dirname(uiSettings.get("_file", os.getcwd()))
    for pattern in uiSettings["configs"]:
        pattern = os.path.expanduser(pattern)
        if not os.path.isabs(pattern):
            pattern = os.path.join(base, pattern)
        for f in sorted(glob.glob(pattern)):
            if os.path.abspath(f) == uiSettings.get("_file"):
                continue
            name = os.path.basename(f)
            if any(fnmatch.fnmatch(name, ex) for ex in uiSettings["exclude"]):
                continue
            if not name.endswith((".yaml", ".yml")):
                continue
            out[os.path.splitext(name)[0]] = os.path.abspath(f)
    return out
