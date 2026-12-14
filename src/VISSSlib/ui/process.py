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


def _jobDays(job):
    """First and last day (``YYYYMMDD``) of a reprocess job, None if unknown."""
    argv = job.get("argv") or []
    try:
        case = argv[argv.index("reprocess") + 2]
    except (ValueError, IndexError):
        return None
    m = re.fullmatch(r"([0-9]{8})(?:-([0-9]{8}))?", case)
    if not m:
        return None
    return m.group(1), m.group(2) or m.group(1)


def _sharingConflicts(busy, name, start, end):
    """
    Running jobs a new job of deployment ``name`` must not share a queue with.

    Jobs of other deployments or of other days of the same deployment can
    share a queue: each waits until the queue is empty, including the other
    job's tasks. Overlapping days of the same deployment cannot: one job
    could rebuild a parent level while the other builds its children from it.
    Jobs whose days are unknown count as overlapping.
    """
    out = []
    for j in busy:
        if j.get("deployment") != name:
            continue
        days = _jobDays(j)
        if days is None or (days[0] <= end and start <= days[1]):
            out.append(j)
    return out


def reprocessArgv(
    ui, settings, case, levels, queue, force, withParents, dryRun, retryBroken=False
):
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
    if retryBroken:
        argv.append("--retry-broken")
    if dryRun:
        argv.append("--dry-run")
    return argv


async def reprocessForm(request):
    name = request.match_info["dep"]
    deps = request.app[uiApp.DEPLOYMENTS]
    config = deps.config(name)
    ui = request.app[uiApp.UI]
    q = request.query
    if q.get("start"):
        start = q["start"]
        end = q.get("end", start)
    else:
        # whole deployment by default: start and end (or today) from the YAML
        first, last = uiApp._deploymentDays(config)
        start = f"{first:%Y%m%d}" if first else ""
        end = f"{last:%Y%m%d}" if last else start
    selected = set(q.get("levels", "").split(",")) - {""}
    preset = {k for k in ["withChildren", "retryBroken"] if q.get(k)}
    levels = status.statusLevels(config)
    if not selected:
        selected = set(reprocess.ALL_LEVELS) & set(levels)
    boxes = "".join(
        f"<label class='pick'><input type='checkbox' name='levels' value='{l}'"
        f"{' checked' if l in selected else ''}><span>{l}"
        f"{' · local, serial' if l in reprocess.SERIAL_LEVELS else ''}</span></label>"
        for l in levels
    )
    queue = _queue(request)
    busy = _activeOnQueue(request, queue)
    busyHtml = "".join(
        f"<div class='notice err'>A reprocess job is already using the queue: "
        f"<a href='/jobs/{j['id']}'>{_esc(j['name'])}</a>. Wait until it is "
        f"done, or share the queue (see Options).</div>"
        for j in busy
    )
    where = (
        "SLURM workers" if ui["mode"] == "slurm" else "local workers on this computer"
    )
    qn = quote(name)

    def switch(n, label):
        checked = " checked" if n in preset else ""
        return (
            f"<label class='switch'><input type='checkbox' name='{n}'{checked}>"
            f"<i></i>{label}</label>"
        )

    body = (
        uiApp.crumbs(("Overview", "/"), (name, f"/d/{qn}"), ("Reprocess", None))
        + f"<h1>Reprocess</h1>{busyHtml}"
        f"<form method='post' action='/d/{qn}/reprocess'>"
        "<div class='panel'><h2 style='margin-top:0'>Days</h2><div class='row'>"
        f"<label class='field'><span>From</span><input name='start' "
        f"value='{_esc(start)}' placeholder='YYYYMMDD' style='width:130px'></label>"
        f"<label class='field'><span>To</span><input name='end' value='{_esc(end)}'"
        f" placeholder='YYYYMMDD' style='width:130px'></label></div></div>"
        "<div class='panel'><h2 style='margin-top:0'>Levels</h2><p class='muted'>"
        "Processed one after the other, in this order.</p>"
        f"<div class='picks'>{boxes}</div></div>"
        "<div class='panel'><h2 style='margin-top:0'>Options</h2><div class='stack'>"
        + switch(
            "force",
            "Redo existing files (otherwise only missing and " "out-of-date files)",
        )
        + "<br>"
        + switch(
            "withChildren",
            "Also all levels that depend on the selected ones (children)",
        )
        + "<br>"
        + switch(
            "retryBroken",
            "Retry broken files (delete their .broken.txt first, level by level)",
        )
        + "<br>"
        + switch("withParents", "Also missing parent levels")
        + "<br>"
        + switch("dryRun", "Dry run: only count the commands")
        + (
            "<br>"
            + switch(
                "shareQueue",
                "Share the queue with the running job: both wait until the "
                "queue is empty, so each takes longer. Not for days of this "
                "deployment that the running job covers",
            )
            if busy
            else ""
        )
        + "</div></div>"
        "<div class='row'><button class='primary'>Start</button>"
        f"<span class='muted'>Queue <code>{_esc(queue)}</code>, {ui['workers']} "
        f"{where}; metaRotation runs on this computer, day after day.</span></div>"
        "</form>"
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
    picked = set(data.getall("levels", []))
    if data.get("withChildren"):
        for l in list(picked & set(allowed)):
            picked |= set(status.descendants(l, config))
    levels = [l for l in allowed if l in picked]
    if not levels:
        raise web.HTTPBadRequest(text="no level selected")
    queue = _queue(request)
    busy = _activeOnQueue(request, queue)
    if busy and not data.get("shareQueue"):
        raise web.HTTPSeeOther(f"/jobs/{busy[0]['id']}")
    conflicts = _sharingConflicts(busy, name, start, end)
    if conflicts:
        links = ", ".join(
            f"<a href='/jobs/{j['id']}'>{_esc(j['name'])}</a>" for j in conflicts
        )
        return uiApp.page(
            request,
            f"{name} reprocess",
            uiApp.crumbs(
                ("Overview", "/"),
                (name, f"/d/{quote(name)}"),
                ("Reprocess", f"/d/{quote(name)}/reprocess"),
            )
            + "<h1>Reprocess</h1>"
            + f"<div class='notice err'>Cannot share the queue: {links} "
            f"covers some of the days {case} of {_esc(name)}. Wait until it "
            "is done, or choose other days.</div>",
        )
    argv = reprocessArgv(
        ui,
        deps.path(name),
        case,
        levels,
        queue,
        force=bool(data.get("force")),
        withParents=bool(data.get("withParents")),
        dryRun=bool(data.get("dryRun")),
        retryBroken=bool(data.get("retryBroken")),
    )
    job = request.app[uiApp.JOBS].submit(
        f"reprocess {name} {case} {','.join(levels)}",
        argv,
        deployment=name,
        kind="reprocess",
        # the orchestrator runs here: it runs metaRotation itself, day after
        # day, and starts the workers (local or SLURM)
        executor="local",
        link=f"/d/{quote(name)}#m{start[:6]}",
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
    cards = []
    for qname, queue in ui["queues"].items():
        os.makedirs(os.path.join(queue, "queue"), exist_ok=True)
        stuck = reprocess.stuckTasks(queue)
        busy = _activeOnQueue(request, queue)
        stopped = os.path.exists(os.path.join(queue, "STOP"))
        qs = reprocess.queueStats(queue)
        stats = [
            ("tasks", qs["depth"]),
            ("leased", qs["leased"]),
            ("in progress", reprocess.processingCount(queue)),
            ("workers", _workerCount(ui, queue)),
        ]
        statHtml = "".join(
            f"<div><div style='font-size:26px;font-weight:700'>{v}</div>"
            f"<div class='muted' style='font-size:12px'>{k}</div></div>"
            for k, v in stats
        )
        extra = []
        if stopped:
            extra.append(uiApp.badge("broken", "paused (STOP)"))
        for j in busy:
            extra.append(
                f"<a href='/jobs/{j['id']}'>{uiApp.badge('waiting', 'job')}</a>"
            )
        stuckHtml = ""
        if stuck:
            stuckHtml = (
                f"<div class='notice err' style='margin-top:12px'>{len(stuck)} "
                "leftover entries (leased, output already there, no worker on "
                f"them). <form class='inline' method='post' "
                f"action='/queues/{qname}/stuck' onsubmit=\"return confirm("
                f"'Remove {len(stuck)} leftover entries?')\"><button "
                "class='small danger'>Remove</button></form></div>"
            )
        cards.append(
            f"<div class='card'><div class='card-title'>{_esc(qname)} "
            f"{' '.join(extra)}</div><div class='meta'><code>{_esc(queue)}</code>"
            f"</div><div class='row' style='gap:28px;margin:6px 0 4px'>{statHtml}"
            f"</div>{stuckHtml}<div class='row' style='margin-top:14px'>"
            f"<form class='row' style='gap:6px' method='post' "
            f"action='/queues/{qname}/workers'><input name='n' type='number' min='1'"
            f" max='50' value='{ui['workers']}' style='width:70px'>"
            f"<button class='small'>Start workers</button></form>"
            f"<form class='inline' method='post' action='/queues/{qname}/stop'>"
            f"<button class='small'>{'Resume' if stopped else 'Pause'}</button>"
            f"</form></div></div>"
        )
    where = "SLURM jobs" if ui["mode"] == "slurm" else "local processes"
    body = (
        "<h1>Queues</h1>"
        f"<p class='muted'>Workers run as {where}. <i>Start workers</i> starts "
        "workers until that many run for the queue; <i>Pause</i> lets them finish "
        "their task and stop leasing new ones.</p>"
        f"<div class='cards' id='queue-cards'>{''.join(cards)}</div>"
        # refresh the cards every 5 s; not while a field in them has focus (the
        # worker count being typed) or the tab is hidden
        "<script>setInterval(async()=>{const c=document.getElementById("
        "'queue-cards');if(document.hidden||c.contains(document.activeElement))"
        "return;try{const r=await fetch(location.href,{cache:'no-store'});"
        "if(!r.ok)return;const n=new DOMParser().parseFromString(await r.text(),"
        "'text/html').getElementById('queue-cards');if(n)c.innerHTML=n.innerHTML;"
        "}catch(e){}},5000)</script>"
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


def reprocessLink(name, day, level, withChildren=False, retryBroken=False):
    """Link to the reprocess form with one level (and options) preselected."""
    q = {"start": day, "levels": level}
    if withChildren:
        q["withChildren"] = "1"
    if retryBroken:
        q["retryBroken"] = "1"
    return f"/d/{quote(name)}/reprocess?" + urlencode(q)


def dayButtons(name, day, config):
    """Quicklook button of the day view (reprocess links: :func:`reprocessLink`)."""
    qlButton = (
        f"<form class='inline' method='post' action='/d/{quote(name)}/quicklooks'>"
        f"<input type='hidden' name='case' value='{day}'>"
        f"<button class='small'>Redraw quicklooks</button></form>"
    )
    return qlButton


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
