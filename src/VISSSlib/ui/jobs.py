"""Jobs started from the UI, recorded as JSON files with a log each."""

import datetime
import json
import os
import re
import uuid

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
        now = datetime.datetime.now()
        jobId = f"{now:%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
        exe = self.executor(executor or self.uiSettings["mode"])
        job = dict(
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
        with open(self._path(jobId)) as f:
            job = json.load(f)
        if job["state"] not in FINAL and job["handle"] is not None:
            st = self.executor(job["executor"]).state(job["handle"], job["rc"])
            if st != job["state"]:
                job["state"] = st
                self._save(job)
        return job

    def list(self, n=100):
        """Newest ``n`` jobs."""
        ids = sorted(
            (f[:-5] for f in os.listdir(self.dir) if f.endswith(".json")),
            reverse=True,
        )[:n]
        return [self.get(i) for i in ids]

    def active(self, deployment=None, kind=None):
        """Jobs that are queued or running, optionally filtered."""
        return [
            j
            for j in self.list()
            if j["state"] not in FINAL
            and (deployment is None or j["deployment"] == deployment)
            and (kind is None or j["kind"] == kind)
        ]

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
