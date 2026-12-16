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
import json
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


def _taskOutput(taskFile):
    """
    Output file of a queued ``runCommandInQueue`` task, or None.

    The task file holds ``{"payload": [[module, function], [[command, fOut]],
    kwargs, ...], ...}``.
    """
    try:
        with open(taskFile) as f:
            task = json.load(f)
        (module, function), args = task["payload"][:2]
        if function != "runCommandInQueue":
            return None
        fOut = args[0][1]
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        return None
    return fOut if isinstance(fOut, str) and fOut else None


def _taskFinished(taskFile):
    """
    Whether a queued task already left its terminal artifact.

    ``runCommandInQueue`` only succeeds when ``fOut``, ``fOut.nodata`` or
    ``fOut.broken.txt`` exists, so one of them newer than the task file (its
    enqueue time; a lease renames the file and keeps the mtime) means the
    task ran to the end.
    """
    fOut = _taskOutput(taskFile)
    if fOut is None:
        return False
    try:
        enqueued = os.path.getmtime(taskFile)
    except OSError:
        return False
    for f in (fOut, f"{fOut}.nodata", f"{fOut}.broken.txt"):
        try:
            if os.path.getmtime(f) >= enqueued:
                return True
        except OSError:
            pass
    return False


def removeFinishedLeased(queue):
    """
    Remove leased task files whose task already finished.

    On NFS, taskqueue's ``delete()`` can miss the leased file name (it only
    removes the names recorded in ``movement/<id>``), so a finished task stays
    in ``queue/`` until its lease runs out and the queue never looks drained.
    Call this only while no task is processing: a running task may have a
    fresh output from an earlier run.

    Returns
    -------
    int
        Number of removed task files.
    """
    now = time.time()
    n = 0
    for f in glob.glob(os.path.join(queue, "queue", "*")):
        name = os.path.basename(f)
        try:
            leaseEnd, ident = name.split("--", 1)
            if int(leaseEnd) <= now:
                continue  # not leased: a worker will pick it up
        except ValueError:
            continue
        if not _taskFinished(f):
            continue
        log.warning(
            f"task {ident} is finished ({_taskOutput(f)} exists) but its "
            f"queue file stayed; removing {f}"
        )
        tools.tryRemovingFile(f)
        tools.tryRemovingFile(os.path.join(queue, "movement", ident.rsplit(".", 1)[0]))
        n += 1
    return n


def processingDir(queue):
    """Working directory of the workers of a queue (``*.processing.txt``)."""
    path = os.path.join(queue, "processing")
    os.makedirs(path, exist_ok=True)
    return path


def processingCount(queue):
    """Commands being processed by workers started for this queue."""
    return len(glob.glob(os.path.join(processingDir(queue), "*.processing.txt")))


def localWorkerPids(queue):
    """
    PIDs of local ``python -m VISSSlib worker <queue>`` processes.

    Forked worker processes share the command line of their parent; only the
    top process of each worker is counted.
    """
    queue = os.path.abspath(queue)
    found = {}
    for d in glob.glob("/proc/[0-9]*"):
        try:
            with open(f"{d}/cmdline", "rb") as f:
                argv = f.read().decode(errors="replace").split("\0")
            with open(f"{d}/stat") as f:
                ppid = int(f.read().rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            continue
        try:
            i = argv.index("worker")
        except ValueError:
            continue
        if argv[i - 2 : i] == ["-m", "VISSSlib"] and len(argv) > i + 1:
            if os.path.abspath(argv[i + 1]) == queue:
                found[int(os.path.basename(d))] = ppid
    return sorted(pid for pid, ppid in found.items() if ppid not in found)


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
    restarted if they died) every ``workerCheckSeconds``. A leased task file
    whose task already finished (see :func:`removeFinishedLeased`) is removed
    instead of waiting for its lease to run out.
    """
    log.info(f"waiting for {label} to drain")
    stableEmpty = 0
    stableIdle = 0
    lastWorkerCheck = time.time()
    lastLog = 0.0
    while True:
        qd, pc = queueDepth(queue), processingCount(queue)
        # tasks left but nothing processing: a finished task may have stayed
        # in the queue under its lease (taskqueue delete() on NFS); its
        # output tells. Two polls in a row avoid the moment between leasing
        # a task and starting it.
        stableIdle = stableIdle + 1 if (qd > 0 and pc == 0) else 0
        if stableIdle >= 2 and removeFinishedLeased(queue):
            qd = queueDepth(queue)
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


def cleanUpBroken(level, settings, case, queue, camera=None):
    """
    Delete the .broken.txt sentinels of a level so that they are retried.

    Returns
    -------
    int
        Number of removed sentinels.
    """
    config = tools.readSettings(settings)
    cameras = [camera] if camera else camerasForLevel(level, config)
    n = 0
    for cam in cameras:
        for dp in products.DataProductRange(level, case, settings, queue, camera=cam):
            n += len(dp.listBroken())
            dp.cleanUpBroken()
    return n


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
    retryBroken=False,
):
    """
    Process one level completely.

    With ``retryBroken``, the level's .broken.txt sentinels are deleted
    first (not in a dry run, which only counts them), so the files are made
    again. This happens right before the level is processed, i.e. after its
    parents were redone.

    Returns
    -------
    int
        Number of commands (for metaRotation: days) that were pending.
    """
    import taskqueue

    if retryBroken:
        if dryRun:
            nBroken = sum(countBroken(settings, case, [level], queue, camera).values())
            log.info(f"{level}: would retry {nBroken} broken file(s) [dry run]")
        else:
            nBroken = cleanUpBroken(level, settings, case, queue, camera)
            log.info(f"{level}: removed {nBroken} broken sentinel(s) to retry them")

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
    retryBroken=False,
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
    retryBroken : bool, optional
        Delete the .broken.txt sentinels of each level right before its
        first pass so the files are retried (default False). Files that
        break again are not retried in the sweep passes.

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
            retryBroken=retryBroken,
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
    result["broken"] = countBroken(settings, case, levels, queue, camera)
    for level, n in result["broken"].items():
        if n:
            log.error(f"{level}: {n} broken file(s) in {case}")
    log.info("all levels complete")
    return result


def countBroken(settings, case, levels, queue, camera=None):
    """Number of .broken.txt sentinels per level in a case range."""
    config = tools.readSettings(settings)
    out = {}
    for level in levels:
        cameras = [camera] if camera else camerasForLevel(level, config)
        n = 0
        for cam in cameras:
            p = products.DataProductRange(level, case, settings, queue, camera=cam)
            n += len(p.listBroken())
        out[level] = n
    return out


def redrawQuicklooks(settings, case, skipExisting=False):
    """
    Draw all quicklooks of a day or range again.

    Each quicklook is tried on its own; a failure is logged and does not stop
    the others.

    Parameters
    ----------
    settings : str
        Deployment settings file.
    case : str
        Days, see :func:`tools.getCaseRange`.
    skipExisting : bool, optional
        Keep existing quicklooks (default False: redraw).

    Returns
    -------
    dict
        Quicklook name -> "ok" or the error message.
    """
    from . import quicklooks as ql

    config = tools.readSettings(settings)
    perCamera = [
        ("level0Quicklook", ql.level0Quicklook),
        ("metaFramesQuicklook", ql.metaFramesQuicklook),
        ("createLevel1detectQuicklook", ql.createLevel1detectQuicklook),
    ]
    combined = []
    if config.level1match.processL1match:
        combined += [
            ("metaRotationQuicklook", ql.metaRotationQuicklook),
            ("createLevel1matchQuicklook", ql.createLevel1matchQuicklook),
            (
                "createLevel1matchParticlesQuicklook",
                ql.createLevel1matchParticlesQuicklook,
            ),
            ("createLevel2matchQuicklook", ql.createLevel2matchQuicklook),
            ("createLevel2trackQuicklook", ql.createLevel2trackQuicklook),
        ]
    if config.level2.processL2detect:
        perCamera.append(
            ("createLevel2detectQuicklook", ql.createLevel2detectQuicklook)
        )
    if config.level3.combinedRiming.processRetrieval:
        combined.append(("createLevel3RimingQuicklook", ql.createLevel3RimingQuicklook))

    result = {}

    def attempt(label, func, *args):
        try:
            func(*args, skipExisting=skipExisting)
            result[label] = "ok"
        except Exception as e:  # noqa: BLE001 - keep going with the others
            log.error(f"{label} failed: {e}")
            result[label] = f"{type(e).__name__}: {e}"

    for name, func in perCamera:
        for camera in ["leader", "follower"]:
            attempt(f"{name} {camera}", func, case, camera, config)
    for name, func in combined:
        attempt(name, func, case, config)
    return result


def queueStats(queue):
    """
    Counts of a queue in one pass over its directory.

    Returns
    -------
    dict
        ``depth`` (all tasks), ``leased`` (lease in the future) and
        ``leasedFiles``.
    """
    now = time.time()
    depth = 0
    leased = []
    try:
        entries = os.scandir(os.path.join(queue, "queue"))
    except FileNotFoundError:
        return dict(depth=0, leased=0, leasedFiles=[])
    with entries:
        for e in entries:
            depth += 1
            try:
                if int(e.name.split("--")[0]) > now:
                    leased.append(e.path)
            except ValueError:
                pass
    return dict(depth=depth, leased=len(leased), leasedFiles=sorted(leased))


def queueTasks(queue, leasedOnly=False):
    """
    Tasks in a queue.

    Parameters
    ----------
    queue : str
        Task queue directory.
    leasedOnly : bool, optional
        Only tasks with a lease in the future (being processed).

    Returns
    -------
    list of dict
        ``file``, ``leasedUntil`` (POSIX time, 0 if not leased), ``command``
        and ``output`` (None if the task is not a VISSSlib command).
    """
    import json

    if leasedOnly:
        candidates = queueStats(queue)["leasedFiles"]
    else:
        candidates = sorted(glob.glob(os.path.join(queue, "queue", "*")))
    out = []
    for f in candidates:
        try:
            ts = int(os.path.basename(f).split("--")[0])
        except ValueError:
            continue
        command = output = None
        try:
            with open(f) as fh:
                payload = json.load(fh)["payload"]
            command, output = payload[1][0]
        except (OSError, ValueError, KeyError, IndexError, TypeError):
            pass
        out.append(dict(file=f, leasedUntil=ts, command=command, output=output))
    return out


def stuckTasks(queue):
    """
    Leased tasks whose work is already finished.

    When a worker dies after writing its output, the task stays leased until
    the lease expires (6 h) and blocks the drain. Such a task has a lease in
    the future, its output (or a .nodata/.broken.txt sentinel) exists, and no
    worker processes it.

    Returns
    -------
    list of dict
        See :func:`queueTasks`.
    """
    processing = {
        os.path.basename(f)[: -len(".processing.txt")]
        for f in glob.glob(os.path.join(processingDir(queue), "*.processing.txt"))
    }
    stuck = []
    for t in queueTasks(queue, leasedOnly=True):
        o = t["output"]
        if not o or os.path.basename(o) in processing:
            continue
        if any(os.path.exists(o + s) for s in ["", ".nodata", ".broken.txt"]):
            stuck.append(t)
    return stuck


def deleteTasks(queue, taskFiles):
    """Remove task files from a queue (only files inside ``queue/queue``)."""
    base = os.path.realpath(os.path.join(queue, "queue"))
    n = 0
    for f in taskFiles:
        real = os.path.realpath(f)
        if os.path.dirname(real) != base:
            raise ValueError(f"{f} is not in {base}")
        if os.path.exists(real):
            os.remove(real)
            n += 1
    return n
