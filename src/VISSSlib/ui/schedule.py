"""Schedule tab: nightly pass, worker window, transfer notifications, cron."""

import asyncio
import datetime
import os
from urllib.parse import quote

from aiohttp import web

from .. import reprocess, scheduler
from . import app as uiApp


def _esc(x):
    return uiApp.esc(x)


def _nextPass(schedule, now):
    times = []
    for slot in schedule["passTimes"]:
        t = datetime.datetime.combine(now.date(), scheduler._hm(slot))
        if t <= now:
            t += datetime.timedelta(days=1)
        times.append(t)
    return min(times) if times else None


def passSummary(res):
    """One line about a pass result."""
    if res is None:
        return "no pass yet"
    dry = " (dry run)" if res.get("dryRun") else ""
    per = ", ".join(f"{k} {v}" for k, v in sorted(res.get("perLevel", {}).items()))
    txt = (
        f"pass {res.get('started', '')}{dry}: metaRotation {res.get('metaRotation')} "
        f"({res.get('metaRotationPending')} day(s) pending), "
        f"{res.get('commands')} command(s){' would be' if dry else ''} queued"
        + (f" [{per}]" if per else "")
    )
    if res.get("warnings"):
        txt += " – " + "; ".join(res["warnings"])
    return txt


def _tail(path, n=150):
    try:
        with open(path) as f:
            return "".join(f.readlines()[-n:])
    except OSError:
        return ""


async def schedulePage(request, message=None, text=None, error=None):
    import yaml

    ui = request.app[uiApp.UI]
    s = scheduler.loadSchedule(ui)
    now = datetime.datetime.now()
    queue = ui["queues"]["scheduled"]
    os.makedirs(os.path.join(queue, "queue"), exist_ok=True)
    nxt = _nextPass(s, now)
    deps = await asyncio.get_running_loop().run_in_executor(
        None, scheduler.activeDeployments, ui, s
    )
    state = []
    state.append(
        uiApp.badge("waiting" if s["dryRun"] else "complete")
        + (" dry run: nothing is processed" if s["dryRun"] else " live")
    )
    if s["paused"]:
        state.append(uiApp.badge("broken") + " paused")
    state.append(
        f"worker window {s['window']['start']}–{s['window']['end']}: "
        f"{'inside' if scheduler.inWindow(s, now) else 'outside'} now"
    )
    if nxt:
        state.append(f"next pass {nxt:%a %H:%M}")
    state.append(
        f"scheduled queue: {reprocess.queueDepth(queue)} task(s)"
        + (", STOP set" if os.path.exists(scheduler.stopFile(queue)) else "")
    )
    rows = []
    for name in deps:
        res = scheduler.lastPassResult(ui, name)
        active = request.app[uiApp.JOBS].active(deployment=name, kind="pass")
        running = f" <a href='/jobs/{active[0]['id']}'>running</a>" if active else ""
        rows.append(
            f"<tr><td><a href='/d/{quote(name)}'>{_esc(name)}</a></td>"
            f"<td>{scheduler.lookbackOf(s, name)}</td>"
            f"<td>{_esc(passSummary(res))}{running}</td>"
            f"<td><form class='inline' method='post' "
            f"action='/schedule/pass/{quote(name)}'><button>Run pass now"
            f"</button></form></td></tr>"
        )
    try:
        lines = scheduler.cronLines(ui)
        try:
            current = [l for l in scheduler.currentCron() if scheduler.CRON_TAG in l]
            installed = _esc("\n".join(current)) if current else "none"
        except ValueError as e:
            installed = _esc(e)
        cron = (
            f"<p>Installed:</p><pre>{installed}</pre><p>Lines to install:</p><pre>"
            + _esc("\n".join(lines))
            + "</pre>"
            "<form class='inline' method='post' action='/schedule/cron/install' "
            "onsubmit=\"return confirm('Change the crontab of this user?')\">"
            "<button>Install cron lines</button></form> "
            "<form class='inline' method='post' action='/schedule/cron/remove' "
            "onsubmit=\"return confirm('Remove the VISSS lines from the crontab?')\">"
            "<button>Remove cron lines</button></form>"
        )
    except (ValueError, FileNotFoundError) as e:
        cron = f"<p class='muted'>{_esc(e)}</p>"
    if text is None:
        text = yaml.safe_dump(s, sort_keys=False)
    body = (
        "<h1>Schedule</h1>"
        + (f"<p><b>{_esc(message)}</b></p>" if message else "")
        + (f"<pre class='err'>{_esc(error)}</pre>" if error else "")
        + "<p>"
        + "<br>".join(state)
        + "</p>"
        "<form class='inline' method='post' action='/schedule/pause'>"
        f"<button>{'Resume' if s['paused'] else 'Pause'}</button></form> "
        "<form class='inline' method='post' action='/schedule/tick'>"
        "<button>Run scheduler round now</button></form>"
        "<h2>Deployments</h2>"
        + (
            "<table><tr><th>deployment</th><th>lookback</th><th>last pass</th>"
            f"<th></th></tr>{''.join(rows)}</table>"
            if rows
            else "<p class='muted'>No active deployment (live or in allow).</p>"
        )
        + "<h2>Settings</h2>"
        "<form method='post' action='/schedule' onsubmit=\"return "
        "!/dryRun:\\s*false/.test(this.text.value) || confirm('dryRun is false: "
        "passes will process and queue data and workers will start. Continue?')\">"
        f"<textarea name='text' rows='24' style='width:100%;font-family:monospace'>"
        f"{_esc(text)}</textarea><p><button>Save</button> "
        "<span class='muted'>The previous version is kept in the state "
        "directory (backups/).</span></p></form>"
        "<h2>Scheduler log</h2>"
        f"<pre>{_esc(_tail(scheduler.schedulerLog(ui)))}</pre>"
        f"<h2>Cron</h2>{cron}"
    )
    return uiApp.page(request, "Schedule", body)


async def scheduleView(request):
    return await schedulePage(request)


async def scheduleSave(request):
    import yaml

    ui = request.app[uiApp.UI]
    data = await request.post()
    text = data.get("text", "")
    try:
        s = yaml.safe_load(text)
        if not isinstance(s, dict):
            raise ValueError("the schedule must be a mapping")
        full = scheduler.loadSchedule(ui)
        window = s.pop("window", None) or {}
        full.update(s)
        full["window"].update(window)
        scheduler.saveSchedule(ui, full)
    except (ValueError, yaml.YAMLError) as e:
        return await schedulePage(request, text=text, error=f"Not saved: {e}")
    raise web.HTTPSeeOther("/schedule")


async def pause(request):
    ui = request.app[uiApp.UI]
    s = scheduler.loadSchedule(ui)
    s["paused"] = not s["paused"]
    scheduler.saveSchedule(ui, s)
    raise web.HTTPSeeOther("/schedule")


async def runTick(request):
    ui = request.app[uiApp.UI]
    msgs = await asyncio.get_running_loop().run_in_executor(
        None, lambda: scheduler.tick(ui, jobs=request.app[uiApp.JOBS])
    )
    return await schedulePage(request, message=" | ".join(msgs))


async def passNow(request):
    ui = request.app[uiApp.UI]
    name = request.match_info["dep"]
    path = request.app[uiApp.DEPLOYMENTS].path(name)
    s = scheduler.loadSchedule(ui)
    job = scheduler.startPass(
        ui, s, name, path, datetime.datetime.now(), request.app[uiApp.JOBS]
    )
    if job is None:
        active = request.app[uiApp.JOBS].active(deployment=name, kind="pass")
        raise web.HTTPSeeOther(f"/jobs/{active[0]['id']}")
    raise web.HTTPSeeOther(f"/jobs/{job['id']}")


async def cronInstall(request):
    ui = request.app[uiApp.UI]
    try:
        scheduler.installCron(ui)
        msg = "cron lines installed"
    except Exception as e:  # noqa: BLE001 - show the reason
        msg = f"failed: {e}"
    return await schedulePage(request, message=msg)


async def cronRemove(request):
    try:
        scheduler.removeCron()
        msg = "cron lines removed"
    except Exception as e:  # noqa: BLE001 - show the reason
        msg = f"failed: {e}"
    return await schedulePage(request, message=msg)


def routes():
    return [
        web.get("/schedule", scheduleView),
        web.post("/schedule", scheduleSave),
        web.post("/schedule/pause", pause),
        web.post("/schedule/tick", runTick),
        web.post("/schedule/pass/{dep}", passNow),
        web.post("/schedule/cron/install", cronInstall),
        web.post("/schedule/cron/remove", cronRemove),
    ]
