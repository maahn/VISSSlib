"""Jobs started from the UI, recorded as JSON files with a log each."""

import datetime
import json
import os
import re
import time
import uuid
from typing import Any

from . import executor as executorModule

FINAL = ["done", "failed", "lost", "cancelled"]

#: Levels that always run locally, also in SLURM mode: metaRotation must be
#: processed day after day in order (each day starts from the previous one),
#: so it gains nothing from SLURM and must not be split across workers.
LOCAL_ONLY_LEVELS = ["metaRotation"]


def executorFor(levels, mode):
    """
    Executor for a job that processes ``levels``.

    Parameters
    ----------
    levels : list of str
        Levels the job processes.
    mode : str
        UI mode, ``local`` or ``slurm``.

    Returns
    -------
    str
        ``local`` if any level is in :data:`LOCAL_ONLY_LEVELS`, else ``mode``.
    """
    if any(level in LOCAL_ONLY_LEVELS for level in levels):
        return "local"
    return mode


class JobManager:
    """
    Start jobs and keep their records in ``<stateDir>/jobs``.

    Parameters
    ----------
    uiSettings : dict
        See :mod:`VISSSlib.ui.settings`.
    """

    def __init__(self, uiSettings):
        self.uiSettings = uiSettings
        self.dir = os.path.join(uiSettings["stateDir"], "jobs")
        os.makedirs(self.dir, exist_ok=True)
        self._executors = {}
        # records of finished jobs do not change any more
        self._final = {}
        self._lastPrune = 0.0

    def executor(self, kind):
        if kind not in self._executors:
            self._executors[kind] = executorModule.fromSettings(self.uiSettings, kind)
        return self._executors[kind]

    def _path(self, jobId):
        if not re.fullmatch(r"[0-9]{8}-[0-9]{6}-[0-9a-f]{6}", jobId):
            raise KeyError(jobId)
        return os.path.join(self.dir, f"{jobId}.json")

    def _save(self, job):
        tmp = self._path(job["id"]) + ".tmp"
        with open(tmp, "w") as f:
            json.dump(job, f, indent=1)
        os.replace(tmp, self._path(job["id"]))

    def submit(
        self,
        name,
        argv,
        deployment=None,
        kind=None,
        executor=None,
        link=None,
        cwd=None,
    ):
        """
        Start a job.

        Parameters
        ----------
        name : str
            Short description.
        argv : list of str
            Command.
        deployment : str, optional
            Deployment the job belongs to.
        kind : str, optional
            Type of job, e.g. ``status``; used to avoid duplicates.
        executor : str, optional
            ``local`` or ``slurm``; default the UI mode. Use
            :func:`executorFor` for processing jobs.
        link : str, optional
            UI page with the result of the job.
        cwd : str, optional
            Working directory of the job.

        Returns
        -------
        dict
            The job record.
        """
        if time.time() - self._lastPrune > 3600:
            self._lastPrune = time.time()
            self.prune()
        now = datetime.datetime.now()
        jobId = f"{now:%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
        exe = self.executor(executor or self.uiSettings["mode"])
        job: dict[str, Any] = dict(
            id=jobId,
            name=name,
            deployment=deployment,
            kind=kind,
            argv=list(argv),
            executor=exe.kind,
            log=os.path.join(self.dir, f"{jobId}.log"),
            rc=os.path.join(self.dir, f"{jobId}.rc"),
            created=now.isoformat(timespec="seconds"),
            state="queued",
            handle=None,
            link=link,
        )
        self._save(job)
        try:
            job["handle"] = exe.submit(
                argv, f"visss-{kind or 'job'}", job["log"], job["rc"], cwd=cwd
            )
            job["state"] = "running" if exe.kind == "local" else "queued"
        except Exception as e:  # noqa: BLE001 - record any submit error
            job["state"] = "failed"
            with open(job["log"], "a") as f:
                f.write(f"submit failed: {e}\n")
        self._save(job)
        return job

    def get(self, jobId):
        """Job record with an updated state."""
        if jobId in self._final:
            return self._final[jobId]
        with open(self._path(jobId)) as f:
            job = json.load(f)
        if job["state"] not in FINAL and job["handle"] is not None:
            st = self.executor(job["executor"]).state(job["handle"], job["rc"])
            if st != job["state"]:
                job["state"] = st
                self._save(job)
        if job["state"] in FINAL:
            self._final[jobId] = job
        return job

    def _ids(self):
        """All job ids, newest first."""
        return sorted(
            (f[:-5] for f in os.listdir(self.dir) if f.endswith(".json")),
            reverse=True,
        )

    def list(self, n=100):
        """Newest ``n`` jobs (all with None)."""
        return [self.get(i) for i in self._ids()[:n]]

    def active(self, deployment=None, kind=None):
        """Jobs that are queued or running (of all jobs), optionally filtered."""
        out = []
        for i in self._ids():
            try:
                j = self.get(i)
            except (OSError, ValueError):
                continue
            if (
                j["state"] not in FINAL
                and (deployment is None or j["deployment"] == deployment)
                and (kind is None or j["kind"] == kind)
            ):
                out.append(j)
        return out

    def prune(self, keepDays=60, keepMin=200):
        """
        Delete records and logs of finished jobs older than ``keepDays``; the
        newest ``keepMin`` jobs are always kept.

        Returns
        -------
        int
            Number of deleted jobs.
        """
        cutoff = (datetime.datetime.now() - datetime.timedelta(days=keepDays)).strftime(
            "%Y%m%d-%H%M%S"
        )
        n = 0
        for jobId in self._ids()[keepMin:]:
            if jobId >= cutoff:
                continue
            try:
                job = self.get(jobId)
            except (OSError, ValueError):
                continue
            if job["state"] not in FINAL:
                continue
            for f in [job["log"], job["rc"], self._path(jobId)]:
                try:
                    os.remove(f)
                except OSError:
                    pass
            self._final.pop(jobId, None)
            n += 1
        return n

    def cancel(self, jobId):
        job = self.get(jobId)
        if job["state"] not in FINAL and job["handle"] is not None:
            self.executor(job["executor"]).cancel(job["handle"])
            job["state"] = "cancelled"
            self._save(job)
        return job

    def tail(self, jobId, nBytes=20000):
        """End of the log of a job."""
        job = self.get(jobId)
        try:
            with open(job["log"], "rb") as f:
                f.seek(0, 2)
                size = f.tell()
                f.seek(max(0, size - nBytes))
                return f.read().decode(errors="replace")
        except OSError:
            return ""
