"""Processing from the UI: reprocess jobs, quicklooks, queues and workers."""

import datetime
import os
import re
from urllib.parse import quote, urlencode

from aiohttp import web

from .. import reprocess, status
from . import app as uiApp

CASE_RE = re.compile(r"^[0-9]{8}(-[0-9]{8})?$")


def _esc(x):
    return uiApp.esc(x)


def _queue(request, name="reprocess"):
    return request.app[uiApp.UI]["queues"][name]


def _activeOnQueue(request, queue):
    """Reprocess jobs that drain this queue (one at a time per queue)."""
    return [
        j
        for j in request.app[uiApp.JOBS].active(kind="reprocess")
        if queue in j["argv"]
    ]


def reprocessArgv(ui, settings, case, levels, queue, force, withParents, dryRun):
    """Command of a reprocess job."""
    argv = [
        ui["python"],
        "-m",
        "VISSSlib",
        "reprocess",
        settings,
        case,
        "--levels",
        ",".join(levels),
        "--queue",
        queue,
        "--executor",
        ui["mode"],
        "--workers",
        str(ui["workers"]),
    ]
    if ui["mode"] == "slurm":
        sl = ui["slurm"]
        if sl["partition"]:
            argv += ["--partition", str(sl["partition"])]
        argv += ["--cpus-per-task", str(sl["cpusPerTask"] or 1)]
        if sl["nice"] is not None:
            argv += ["--nice", str(sl["nice"])]
        if sl["timeLimit"]:
            argv += ["--time", str(sl["timeLimit"])]
    elif ui["localJobs"]:
        argv += ["--n-jobs", str(ui["localJobs"])]
    if force:
        argv.append("--force")
    if withParents:
        argv.append("--with-parents")
    if dryRun:
        argv.append("--dry-run")
    return argv


async def reprocessForm(request):
    name = request.match_info["dep"]
    deps = request.app[uiApp.DEPLOYMENTS]
    config = deps.config(name)
    ui = request.app[uiApp.UI]
    q = request.query
    start = q.get("start", "")
    end = q.get("end", start)
    selected = set(q.get("levels", "").split(",")) - {""}
    levels = status.statusLevels(config)
    if not selected:
        selected = set(reprocess.ALL_LEVELS) & set(levels)
    boxes = "".join(
        f"<label style='display:inline-block;min-width:190px'>"
        f"<input type='checkbox' name='levels' value='{l}'"
        f"{' checked' if l in selected else ''}> {l}"
        f"{' (local, serial)' if l in reprocess.SERIAL_LEVELS else ''}</label>"
        for l in levels
    )
    queue = _queue(request)
    busy = _activeOnQueue(request, queue)
    busyHtml = "".join(
        f"<p class='err'>A reprocess job is already using the queue: "
        f"<a href='/jobs/{j['id']}'>{_esc(j['name'])}</a>. Wait until it is "
        f"done.</p>"
        for j in busy
    )
    where = (
        "SLURM workers" if ui["mode"] == "slurm" else "local workers on this computer"
    )
    body = (
        f"<h1><a href='/d/{quote(name)}'>{_esc(name)}</a> reprocess</h1>{busyHtml}"
        f"<form method='post' action='/d/{quote(name)}/reprocess'>"
        f"<p>Days <input name='start' value='{_esc(start)}' size='9' "
        f"placeholder='YYYYMMDD'> to <input name='end' value='{_esc(end)}' "
        f"size='9' placeholder='YYYYMMDD'></p>"
        f"<p>Levels, processed one after the other:<br>{boxes}</p>"
        f"<p><label><input type='checkbox' name='force'> redo existing files "
        f"(otherwise only missing and out-of-date files)</label><br>"
        f"<label><input type='checkbox' name='withParents'> also missing parent "
        f"levels</label><br>"
        f"<label><input type='checkbox' name='dryRun'> dry run (only count)"
        f"</label></p>"
        f"<p><button>Start</button></p></form>"
        f"<p class='muted'>Commands go to the queue <code>{_esc(queue)}</code> and "
        f"are processed by {ui['workers']} {where}. metaRotation always runs on "
        f"this computer, day after day.</p>"
    )
    return uiApp.page(request, f"{name} reprocess", body)


def _checkDay(d):
    try:
        datetime.datetime.strptime(d, "%Y%m%d")
    except ValueError:
        raise web.HTTPBadRequest(text=f"bad day {d!r}, use YYYYMMDD")


async def reprocessSubmit(request):
    name = request.match_info["dep"]
    deps = request.app[uiApp.DEPLOYMENTS]
    config = deps.config(name)
    ui = request.app[uiApp.UI]
    data = await request.post()
    start, end = data.get("start", "").strip(), data.get("end", "").strip()
    _checkDay(start)
    end = end or start
    _checkDay(end)
    if end < start:
        raise web.HTTPBadRequest(text="end before start")
    case = start if start == end else f"{start}-{end}"
    allowed = status.statusLevels(config)
    levels = [l for l in allowed if l in data.getall("levels", [])]
    if not levels:
        raise web.HTTPBadRequest(text="no level selected")
    queue = _queue(request)
    busy = _activeOnQueue(request, queue)
    if busy:
        raise web.HTTPSeeOther(f"/jobs/{busy[0]['id']}")
    argv = reprocessArgv(
        ui,
        deps.path(name),
        case,
        levels,
        queue,
        force=bool(data.get("force")),
        withParents=bool(data.get("withParents")),
        dryRun=bool(data.get("dryRun")),
    )
    job = request.app[uiApp.JOBS].submit(
        f"reprocess {name} {case} {','.join(levels)}",
        argv,
        deployment=name,
        kind="reprocess",
        # the orchestrator runs here: it runs metaRotation itself, day after
        # day, and starts the workers (local or SLURM)
        executor="local",
        link=f"/d/{quote(name)}?month={start[:6]}",
    )
    raise web.HTTPSeeOther(f"/jobs/{job['id']}")


async def quicklookSubmit(request):
    name = request.match_info["dep"]
    deps = request.app[uiApp.DEPLOYMENTS]
    deps.path(name)
    data = await request.post()
    case = data.get("case", "")
    if not CASE_RE.match(case):
        raise web.HTTPBadRequest(text="bad case")
    ui = request.app[uiApp.UI]
    argv = [ui["python"], "-m", "VISSSlib", "quicklooks.redraw", deps.path(name), case]
    job = request.app[uiApp.JOBS].submit(
        f"quicklooks {name} {case}",
        argv,
        deployment=name,
        kind="quicklooks",
        link=f"/d/{quote(name)}/day/{case[:8]}",
    )
    raise web.HTTPSeeOther(f"/jobs/{job['id']}")


def _workerCount(ui, queue):
    if ui["mode"] == "slurm":
        return reprocess.SlurmWorkers(queue).count()
    return len(reprocess.localWorkerPids(queue))


async def queues(request):
    ui = request.app[uiApp.UI]
    rows = []
    for qname, queue in ui["queues"].items():
        os.makedirs(os.path.join(queue, "queue"), exist_ok=True)
        stuck = reprocess.stuckTasks(queue)
        busy = _activeOnQueue(request, queue)
        stopped = os.path.exists(os.path.join(queue, "STOP"))
        jobLinks = " ".join("<a href='/jobs/%s'>job</a>" % j["id"] for j in busy)
        stuckHtml = ""
        if stuck:
            stuckHtml = (
                f"<form method='post' action='/queues/{qname}/stuck' onsubmit="
                f"\"return confirm('Remove {len(stuck)} leftover entries?')\">"
                f"<button>Remove {len(stuck)} leftover entries</button></form>"
            )
        rows.append(
            f"<tr><td><b>{_esc(qname)}</b><br><span class='muted'>{_esc(queue)}"
            f"</span></td><td>{reprocess.queueDepth(queue)}</td>"
            f"<td>{reprocess.leasedCount(queue)}</td>"
            f"<td>{reprocess.processingCount(queue)}</td>"
            f"<td>{_workerCount(ui, queue)}</td>"
            f"<td>{len(stuck)} {stuckHtml}</td>"
            f"<td>{jobLinks}</td>"
            f"<td><form method='post' action='/queues/{qname}/workers'>"
            f"<input name='n' size='2' value='{ui['workers']}'> "
            f"<button>Start workers</button></form> "
            f"<form class='inline' method='post' action='/queues/{qname}/stop'>"
            f"<button>{'Resume' if stopped else 'Pause'}</button></form></td></tr>"
        )
    where = "SLURM jobs" if ui["mode"] == "slurm" else "local processes"
    body = (
        "<h1>Queues and workers</h1>"
        "<table><tr><th>queue</th><th>tasks</th><th>leased</th><th>processing"
        "</th><th>workers</th><th>leftover</th><th>jobs</th><th></th></tr>"
        f"{''.join(rows)}</table>"
        f"<p class='muted'>Workers run as {where}. <i>Start workers</i> starts "
        "workers until that many run for the queue. <i>Leftover</i>: leased "
        "entries whose output already exists and that no worker processes "
        "(e.g. after a worker died); they block the drain until the lease ends."
        "</p>"
    )
    return uiApp.page(request, "Queues", body)


def _queueByName(request):
    qname = request.match_info["queue"]
    queues = request.app[uiApp.UI]["queues"]
    if qname not in queues:
        raise web.HTTPNotFound()
    return queues[qname]


async def startWorkers(request):
    queue = _queueByName(request)
    ui = request.app[uiApp.UI]
    data = await request.post()
    n = data.get("n", "1")
    if not n.isdigit() or not 0 < int(n) <= 50:
        raise web.HTTPBadRequest(text="number of workers 1 ... 50")
    if ui["mode"] == "slurm":
        sl = ui["slurm"]
        workers = reprocess.SlurmWorkers(
            queue,
            partition=sl["partition"],
            cpusPerTask=sl["cpusPerTask"],
            nice=sl["nice"],
            timeLimit=sl["timeLimit"],
            extraArgs=sl["extraArgs"],
            python=ui["python"],
        )
        reprocess.ensureWorkers(workers, int(n))
    else:
        # local workers are started as jobs so they outlive this request
        running = _workerCount(ui, queue)
        for _ in range(max(0, int(n) - running)):
            argv = [ui["python"], "-m", "VISSSlib", "worker", queue]
            if ui["localJobs"]:
                argv += ["--n-jobs", str(ui["localJobs"])]
            request.app[uiApp.JOBS].submit(
                f"worker {os.path.basename(queue)}",
                argv,
                kind="worker",
                executor="local",
                cwd=reprocess.processingDir(queue),
            )
    raise web.HTTPSeeOther("/queues")


async def toggleStop(request):
    """Pause (STOP file: workers finish their task and stop leasing) or resume."""
    queue = _queueByName(request)
    stop = os.path.join(queue, "STOP")
    if os.path.exists(stop):
        os.remove(stop)
    else:
        with open(stop, "w") as f:
            f.write("paused in the UI\n")
    raise web.HTTPSeeOther("/queues")


async def removeStuck(request):
    queue = _queueByName(request)
    stuck = reprocess.stuckTasks(queue)
    reprocess.deleteTasks(queue, [t["file"] for t in stuck])
    raise web.HTTPSeeOther("/queues")


def dayButtons(name, day, config):
    """Buttons of the day view: reprocess links per level, quicklooks."""
    links = {
        level: f"/d/{quote(name)}/reprocess?"
        + urlencode(
            {
                "start": day,
                "levels": ",".join(status.descendants(level, config)),
            }
        )
        for level in status.statusLevels(config)
    }
    qlButton = (
        f"<form class='inline' method='post' action='/d/{quote(name)}/quicklooks'>"
        f"<input type='hidden' name='case' value='{day}'>"
        f"<button>Redraw quicklooks</button></form>"
    )
    return links, qlButton


def routes():
    return [
        web.get("/d/{dep}/reprocess", reprocessForm),
        web.post("/d/{dep}/reprocess", reprocessSubmit),
        web.post("/d/{dep}/quicklooks", quicklookSubmit),
        web.get("/queues", queues),
        web.post("/queues/{queue}/workers", startWorkers),
        web.post("/queues/{queue}/stuck", removeStuck),
        web.post("/queues/{queue}/stop", toggleStop),
    ]
