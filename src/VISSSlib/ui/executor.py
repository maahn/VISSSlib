"""
Where jobs run: local processes or SLURM.

Both executors start a shell command and write its exit code to a file when
it ends, so a job's result can be read even after the UI was restarted.
"""

import os
import shlex
import signal
import subprocess


#: umask of jobs: new files are group-writable (shared data directories)
DEFAULT_UMASK = "002"


def _wrapped(argv, rcFile, umask=DEFAULT_UMASK):
    """Shell command that runs argv and writes the exit code to rcFile.

    The command starts with ``umask <umask>`` (not if ``umask`` is empty),
    so jobs write group-writable files whatever the umask of the process
    that started them (cron, a service, an ssh session) is.
    """
    prefix = f"umask {umask}; " if umask else ""
    return f"{prefix}{shlex.join(argv)}; echo $? > {shlex.quote(rcFile)}"


def _readRc(rcFile):
    try:
        with open(rcFile) as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return None


class Executor:
    """Interface: start, check and stop a job."""

    kind = None

    def submit(self, argv, name, logFile, rcFile, cwd=None):
        """Start ``argv``; returns a handle (str) to query the job later."""
        raise NotImplementedError

    def state(self, handle, rcFile):
        """One of ``queued``, ``running``, ``done``, ``failed``, ``lost``."""
        raise NotImplementedError

    def cancel(self, handle):
        """Stop the job."""
        raise NotImplementedError


class LocalExecutor(Executor):
    """
    Jobs as local processes with low priority.

    Parameters
    ----------
    nice : int, optional
        Niceness of the jobs (default 10), so acquisition and the UI keep
        priority.
    """

    kind = "local"

    def __init__(self, nice=10, umask=DEFAULT_UMASK):
        self.nice = nice
        self.umask = umask

    def submit(self, argv, name, logFile, rcFile, cwd=None):
        cmd = ["sh", "-c", _wrapped(argv, rcFile, self.umask)]
        if self.nice:
            cmd = ["nice", "-n", str(self.nice)] + cmd
        with open(logFile, "ab") as log:
            proc = subprocess.Popen(
                cmd,
                stdout=log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                cwd=cwd,
                start_new_session=True,
            )
        return str(proc.pid)

    def state(self, handle, rcFile):
        rc = _readRc(rcFile)
        if rc is not None:
            return "done" if rc == 0 else "failed"
        pid = int(handle)
        try:
            # reap if it is our child, otherwise only check existence
            done, _ = os.waitpid(pid, os.WNOHANG)
            if done:
                rc = _readRc(rcFile)
                if rc is None:
                    return "lost"
                return "done" if rc == 0 else "failed"
        except ChildProcessError:
            pass
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            rc = _readRc(rcFile)
            if rc is None:
                return "lost"
            return "done" if rc == 0 else "failed"
        except PermissionError:
            pass
        return "running"

    def cancel(self, handle):
        try:
            os.killpg(int(handle), signal.SIGTERM)
        except ProcessLookupError:
            pass


class SlurmExecutor(Executor):
    """
    Jobs submitted with ``sbatch --wrap``.

    Parameters
    ----------
    partition, cpusPerTask, nice, timeLimit : optional
        Passed to sbatch.
    extraArgs : list of str, optional
        Further sbatch arguments.
    umask : str, optional
        umask set at the start of the job (default :data:`DEFAULT_UMASK`).
    """

    kind = "slurm"

    def __init__(
        self,
        partition=None,
        cpusPerTask=1,
        nice=None,
        timeLimit=None,
        extraArgs=(),
        umask=DEFAULT_UMASK,
    ):
        self.umask = umask
        self.partition = partition
        self.cpusPerTask = cpusPerTask
        self.nice = nice
        self.timeLimit = timeLimit
        self.extraArgs = list(extraArgs or [])

    def sbatchArgs(self, argv, name, logFile, rcFile, cwd=None):
        """Arguments of the sbatch call (without running it)."""
        args = ["sbatch", "--parsable", f"--job-name={name}", f"--output={logFile}"]
        if self.partition:
            args.append(f"--partition={self.partition}")
        if self.cpusPerTask:
            args.append(f"--cpus-per-task={self.cpusPerTask}")
        if self.nice is not None:
            args.append(f"--nice={self.nice}")
        if self.timeLimit:
            args.append(f"--time={self.timeLimit}")
        if cwd:
            args.append(f"--chdir={cwd}")
        args += self.extraArgs
        args.append(f"--wrap={_wrapped(argv, rcFile, self.umask)}")
        return args

    def submit(self, argv, name, logFile, rcFile, cwd=None):
        res = subprocess.run(
            self.sbatchArgs(argv, name, logFile, rcFile, cwd),
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip().split(";")[0]

    def state(self, handle, rcFile):
        rc = _readRc(rcFile)
        if rc is not None:
            return "done" if rc == 0 else "failed"
        res = subprocess.run(
            ["squeue", "-h", "-j", str(handle), "-o", "%T"],
            capture_output=True,
            text=True,
        )
        st = res.stdout.strip()
        if st == "PENDING":
            return "queued"
        if st in ["RUNNING", "COMPLETING", "CONFIGURING", "SUSPENDED"]:
            return "running"
        return "lost"

    def cancel(self, handle):
        subprocess.run(["scancel", str(handle)], check=False)


def fromSettings(uiSettings, kind=None):
    """Executor for ``kind`` (default: the UI mode)."""
    kind = kind or uiSettings["mode"]
    if kind == "local":
        return LocalExecutor(
            nice=uiSettings["localNice"], umask=uiSettings.get("umask", DEFAULT_UMASK)
        )
    if kind == "slurm":
        return SlurmExecutor(
            **uiSettings["slurm"], umask=uiSettings.get("umask", DEFAULT_UMASK)
        )
    raise ValueError(f"unknown executor {kind}")
