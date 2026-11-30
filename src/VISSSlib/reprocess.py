"""
Reprocess levels of a deployment, one level after the other.

For each level: generate the commands (the normal DataProduct staleness
check), put them into a file task queue, keep enough workers running and wait
until the queue is drained, then go to the next level. Levels are done one
after the other because a level's staleness check looks at its parents' file
times; computing the work of level N+1 while level N still runs misses work.

After the first pass the levels are checked again (up to ``maxPasses``) and
anything that became pending meanwhile is resubmitted, e.g. because a
separate process completed parent data.

metaRotation is never queued: each day starts from the result of the
previous day, so it runs here, day after day, in this process.

Workers run either as local processes (:class:`LocalWorkers`) or as SLURM
jobs (:class:`SlurmWorkers`). Their job name contains the queue name, so the
workers of different queues can be told apart.
"""

import glob
import os
import subprocess
import sys
import time
from functools import partial

from loguru import logger as log

from . import products, tools
from .status import camerasForLevel

#: canonical order of "all"; level2detect is left out like in qc_report
ALL_LEVELS = [
    "metaFrames",
    "level1detect",
    "metaRotation",
    "level1match",
    "level1track",
    "level2match",
    "level2track",
]

#: levels processed serially in this process instead of the queue
SERIAL_LEVELS = ["metaRotation"]


def queueDepth(queue):
    """Tasks in the queue, waiting or leased."""
    return len(glob.glob(os.path.join(queue, "queue", "*")))


def leasedCount(queue):
    """Tasks currently leased by a worker (lease time in the future)."""
    now = time.time()
    n = 0
    for f in glob.glob(os.path.join(queue, "queue", "*")):
        try:
            if int(os.path.basename(f).split("--")[0]) > now:
                n += 1
        except ValueError:
            pass
    return n


def processingDir(queue):
    """Working directory of the workers of a queue (``*.processing.txt``)."""
    path = os.path.join(queue, "processing")
    os.makedirs(path, exist_ok=True)
    return path


def processingCount(queue):
    """Commands being processed by workers started for this queue."""
    return len(glob.glob(os.path.join(processingDir(queue), "*.processing.txt")))


def workerJobName(queue):
    """Name of the worker jobs of a queue."""
    return f"visss-worker-{os.path.basename(os.path.normpath(queue))}"


class LocalWorkers:
    """
    Workers as local processes (``python -m VISSSlib worker``).

    Parameters
    ----------
    queue : str
        Task queue directory.
    nJobs : int, optional
        Parallel processes per worker (default: half the CPUs).
    nice : int, optional
        Niceness (default 10).
    python : str, optional
        Interpreter (default: the current one).
    """

    def __init__(self, queue, nJobs=None, nice=10, python=None):
        self.queue = queue
        self.nJobs = nJobs or max(1, (os.cpu_count() or 2) // 2)
        self.nice = nice
        self.python = python or sys.executable
        self.procs = []

    def count(self):
        self.procs = [p for p in self.procs if p.poll() is None]
        return len(self.procs)

    def start(self, n):
        logDir = os.path.join(self.queue, "logs")
        os.makedirs(logDir, exist_ok=True)
        for _ in range(n):
            cmd = [self.python, "-m", "VISSSlib", "worker", self.queue]
            cmd += ["--n-jobs", str(self.nJobs)]
            if self.nice:
                cmd = ["nice", "-n", str(self.nice)] + cmd
            logFile = os.path.join(
                logDir, f"worker-{time.strftime('%Y%m%d-%H%M%S')}.log"
            )
            with open(logFile, "ab") as f:
                self.procs.append(
                    subprocess.Popen(
                        cmd,
                        cwd=processingDir(self.queue),
                        stdout=f,
                        stderr=subprocess.STDOUT,
                        stdin=subprocess.DEVNULL,
                    )
                )
            log.info(f"started local worker: {' '.join(cmd)}")


class SlurmWorkers:
    """
    Workers as SLURM jobs named after the queue.

    Parameters
    ----------
    queue : str
        Task queue directory.
    partition, cpusPerTask, nice, timeLimit, extraArgs : optional
        Passed to sbatch; the worker uses ``cpusPerTask`` processes.
    python : str, optional
        Interpreter on the compute nodes (default: the current one).
    """

    def __init__(
        self,
        queue,
        partition=None,
        cpusPerTask=1,
        nice=None,
        timeLimit=None,
        extraArgs=(),
        python=None,
    ):
        from .ui.executor import SlurmExecutor

        self.queue = queue
        self.cpusPerTask = cpusPerTask or 1
        self.python = python or sys.executable
        self.executor = SlurmExecutor(
            partition=partition,
            cpusPerTask=cpusPerTask,
            nice=nice,
            timeLimit=timeLimit,
            extraArgs=extraArgs,
        )

    def count(self):
        """Running and pending worker jobs of this queue."""
        try:
            out = subprocess.run(
                [
                    "squeue",
                    "-h",
                    "-u",
                    os.environ.get("USER", ""),
                    "-n",
                    workerJobName(self.queue),
                    "-o",
                    "%i",
                ],
                capture_output=True,
                text=True,
                timeout=60,
            ).stdout
        except Exception as e:  # noqa: BLE001 - squeue hiccups
            log.warning(f"squeue failed ({e}), assuming 0 workers")
            return 0
        return len([l for l in out.splitlines() if l.strip()])

    def start(self, n):
        logDir = os.path.join(self.queue, "logs")
        os.makedirs(logDir, exist_ok=True)
        argv = [self.python, "-m", "VISSSlib", "worker", self.queue]
        argv += ["--n-jobs", str(self.cpusPerTask)]
        for _ in range(n):
            rc = os.path.join(logDir, f"worker-{time.time():.0f}.rc")
            jobId = self.executor.submit(
                argv,
                workerJobName(self.queue),
                os.path.join(logDir, "worker-%j.log"),
                rc,
                cwd=processingDir(self.queue),
            )
            log.info(f"submitted SLURM worker {jobId} for {self.queue}")


def ensureWorkers(workers, target):
    """Start workers until ``target`` run for the queue."""
    running = workers.count()
    if running < target:
        log.info(f"{running}/{target} worker(s) running, starting {target - running}")
        workers.start(target - running)


def waitForDrain(
    label,
    queue,
    workers,
    nWorkers,
    pollSeconds=30,
    workerCheckSeconds=300,
    logSeconds=300,
):
    """
    Wait until the queue is empty and nothing is processed any more.

    The queue is looked at every ``pollSeconds``; workers are checked (and
    restarted if they died) every ``workerCheckSeconds``.
    """
    log.info(f"waiting for {label} to drain")
    stableEmpty = 0
    lastWorkerCheck = time.time()
    lastLog = 0.0
    while True:
        qd, pc = queueDepth(queue), processingCount(queue)
        now = time.time()
        if now - lastLog >= logSeconds or (qd == 0 and pc == 0):
            log.info(f"{label}: queue depth {qd}, processing {pc}")
            lastLog = now
        if qd == 0 and pc == 0:
            stableEmpty += 1
            # two empty polls in a row: avoid the moment between two tasks
            if stableEmpty >= 2:
                break
        else:
            stableEmpty = 0
            if now - lastWorkerCheck >= workerCheckSeconds:
                ensureWorkers(workers, nWorkers)
                lastWorkerCheck = now
        time.sleep(pollSeconds)
    log.info(f"{label} drained")


def generateCommands(level, settings, case, queue, camera, skipExisting, withParents):
    """Commands needed for a level, per camera: {camera: [commands]}."""
    config = tools.readSettings(settings)
    cameras = [camera] if camera else camerasForLevel(level, config)
    out = {}
    for cam in cameras:
        p = products.DataProductRange(level, case, settings, queue, camera=cam)
        out[cam] = (
            tools._aggregate(
                [
                    dp.generateAllCommands(
                        skipExisting=skipExisting, withParents=withParents
                    )
                    for dp in p
                ]
            )
            or []
        )
    return out


def processLevel(
    level,
    settings,
    case,
    queue,
    workers,
    nWorkers,
    camera=None,
    skipExisting=True,
    withParents=False,
    dryRun=False,
    pollSeconds=30,
):
    """
    Process one level completely.

    Returns
    -------
    int
        Number of commands (for metaRotation: days) that were pending.
    """
    import taskqueue

    cmds = generateCommands(
        level, settings, case, queue, camera, skipExisting, withParents
    )
    total = sum(len(c) for c in cmds.values())
    for cam, c in cmds.items():
        log.info(
            f"{level} ({cam}): {len(c)} command(s){' [dry run]' if dryRun else ''}"
        )
    if dryRun or total == 0:
        return total

    if level in SERIAL_LEVELS:
        from . import matching

        log.info(f"{level}: running day after day in this process")
        matching.createMetaRotation(case, settings, skipExisting=skipExisting)
        return total

    tq = taskqueue.TaskQueue(f"fq://{queue}")
    for cam, c in cmds.items():
        if c:
            tq.insert([partial(tools.runCommandInQueue, x) for x in c])
            log.info(f"{level} ({cam}): sent {len(c)} command(s) to {queue}")
    ensureWorkers(workers, nWorkers)
    waitForDrain(level, queue, workers, nWorkers, pollSeconds=pollSeconds)
    return total


def reprocess(
    settings,
    case,
    levels,
    queue,
    workers,
    nWorkers=2,
    camera=None,
    skipExisting=True,
    withParents=False,
    dryRun=False,
    maxPasses=5,
    pollSeconds=30,
):
    """
    Reprocess levels one after the other, then sweep until nothing is left.

    Parameters
    ----------
    settings : str
        Deployment settings file.
    case : str or int
        Days, see :func:`tools.getCaseRange`; 0 is the whole deployment.
    levels : list of str or "all"
        Levels in processing order; "all" is :data:`ALL_LEVELS`.
    queue : str
        Task queue directory.
    workers : LocalWorkers or SlurmWorkers
        Where the queue is drained.
    nWorkers : int, optional
        Workers (local processes or SLURM jobs) kept running (default 2).
    camera : str, optional
        Only this camera.
    skipExisting : bool, optional
        False forces the first pass to redo all files (default True). The
        sweep passes always skip up-to-date files.
    withParents : bool, optional
        Also generate missing parent commands.
    dryRun : bool, optional
        Only count the commands.
    maxPasses : int, optional
        Sweep passes after the first pass (default 5).
    pollSeconds : int, optional
        Queue polling interval.

    Returns
    -------
    dict
        Level -> number of commands of the first pass; ``passes``: number of
        sweep passes that found work.
    """
    # commands run in the workers' directory
    settings = os.path.abspath(settings)
    queue = os.path.abspath(queue)
    if levels == "all" or levels == ["all"]:
        levels = ALL_LEVELS
    unknown = [l for l in levels if l not in tools.LEVEL_REGISTRY]
    if unknown:
        raise ValueError(f"unknown level(s): {unknown}")
    os.makedirs(queue, exist_ok=True)
    log.info(
        f"reprocess {levels} case={case} skipExisting={skipExisting} "
        f"queue={queue} workers={nWorkers} dryRun={dryRun}"
    )
    kw = dict(
        camera=camera,
        withParents=withParents,
        dryRun=dryRun,
        pollSeconds=pollSeconds,
    )
    result = {}
    for level in levels:
        result[level] = processLevel(
            level,
            settings,
            case,
            queue,
            workers,
            nWorkers,
            skipExisting=skipExisting,
            **kw,
        )
    result["passes"] = 0
    if dryRun:
        return result
    for passNum in range(1, maxPasses + 1):
        passTotal = sum(
            processLevel(
                level, settings, case, queue, workers, nWorkers, skipExisting=True, **kw
            )
            for level in levels
        )
        if passTotal == 0:
            break
        result["passes"] = passNum
        log.info(f"sweep pass {passNum}/{maxPasses} resubmitted {passTotal} command(s)")
    else:
        log.warning(
            f"still new work after {maxPasses} sweep passes; a concurrent "
            "process keeps adding work, or something upstream needs a look"
        )
    log.info("all levels complete")
    return result
