"""Schedule tab: nightly pass, worker window, transfer notifications, cron."""

import asyncio
import datetime
import os
from urllib.parse import quote

from aiohttp import web

from .. import reprocess, scheduler, tools
from . import app as uiApp
from . import theme
from .settings import findConfigs

esc = theme.esc


def _nextPass(schedule, now):
    times = []
    for slot in schedule["passTimes"]:
        t = datetime.datetime.combine(now.date(), scheduler._hm(slot))
        if t <= now:
            t += datetime.timedelta(days=1)
        times.append(t)
    return min(times) if times else None


def passSummary(res, short=False):
    """One line about a pass result."""
    if res is None:
        return "no pass yet"
    dry = " (dry run)" if res.get("dryRun") else ""
    started = str(res.get("started", "")).replace("T", " ")[:16]
    if short:
        return (
            f"{started}{dry}: {res.get('commands')} command(s), "
            f"metaRotation {res.get('metaRotationPending')} day(s) pending"
        )
    per = ", ".join(f"{k} {v}" for k, v in sorted(res.get("perLevel", {}).items()))
    txt = (
        f"{started}{dry}: metaRotation {res.get('metaRotation')} "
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


def _allDeployments(ui):
    """name -> live? for all configs."""
    out = {}
    for name, path in findConfigs(ui).items():
        try:
            out[name] = str(tools.readSettings(path).end) == "today"
        except Exception:  # noqa: BLE001 - broken configs are shown elsewhere
            continue
    return out


def _switch(name, checked, label):
    return (
        f"<label class='switch'><input type='checkbox' name='{esc(name)}'"
        f"{' checked' if checked else ''}><i></i>{esc(label)}</label>"
    )


def _num(name, value, label, unit=""):
    return (
        f"<label class='field'><span>{esc(label)}</span><div class='row' "
        f"style='gap:6px'><input type='number' min='0' name='{name}' "
        f"value='{esc(value)}' style='width:100px'>"
        f"<span class='muted'>{esc(unit)}</span></div></label>"
    )


def _settingsForm(ui, s):
    days = "".join(
        f"<label class='pick'><input type='checkbox' name='day' value='{d}'"
        f"{' checked' if d in s['window']['days'] else ''}><span>{d.title()}</span>"
        f"</label>"
        for d in scheduler.WEEKDAYS
    )
    rows = []
    for name, live in _allDeployments(ui).items():
        included = (live or name in s["allow"]) and name not in s["deny"]
        override = s["deployments"].get(name, {})
        if override.get("enabled") is False:
            included = False
        lb = override.get("lookback", "")
        rows.append(
            f"<tr><td>{_switch('dep:' + name, included, '')}</td>"
            f"<td><b>{esc(name)}</b></td>"
            f"<td>{theme.badge('waiting', 'live') if live else ''}</td>"
            f"<td><input type='number' min='1' name='lookback:{esc(name)}' "
            f"value='{esc(lb)}' placeholder='{s['lookback']}' style='width:90px'>"
            f"</td></tr>"
        )
    depTable = (
        "<div class='table'><table><tr><th>scheduled</th><th>deployment</th>"
        f"<th></th><th>lookback [days]</th></tr>{''.join(rows)}</table></div>"
        if rows
        else "<p class='muted'>No deployments configured.</p>"
    )
    wasDry = "1" if s["dryRun"] else "0"
    return (
        f"<form method='post' action='/schedule' data-wasdry='{wasDry}' "
        "onsubmit=\"return this.dryRun.checked || this.dataset.wasdry==='0' || "
        "confirm('Dry run is off: passes will process and queue data and workers "
        "will start. Continue?')\">"
        "<div class='panel'><h2 style='margin-top:0'>Mode</h2><div class='row' "
        "style='gap:28px'>"
        + _switch("dryRun", s["dryRun"], "Dry run (only log, process nothing)")
        + _switch("paused", s["paused"], "Paused")
        + "</div></div>"
        "<div class='panel'><h2 style='margin-top:0'>Nightly pass</h2>"
        "<div class='grid'>"
        "<label class='field'><span>Pass times</span><input name='passTimes' "
        f"value='{esc(', '.join(s['passTimes']))}' placeholder='18:00, 03:00'></label>"
        + _num("lookback", s["lookback"], "Lookback", "days")
        + _num("passGraceHours", s["passGraceHours"], "Skip if late by", "hours")
        + "</div></div>"
        "<div class='panel'><h2 style='margin-top:0'>Workers</h2><div class='grid'>"
        "<label class='field'><span>Window start</span><input type='time' "
        f"name='windowStart' value='{esc(s['window']['start'])}'></label>"
        "<label class='field'><span>Window end</span><input type='time' "
        f"name='windowEnd' value='{esc(s['window']['end'])}'></label>"
        + _num("maxWorkers", s["maxWorkers"], "Max. workers")
        + _num("checkEvery", s["checkEvery"], "Check every", "min")
        + _num("startDelay", s["startDelay"], "Start after pass", "min")
        + "</div><div class='field' style='margin-top:14px'><span>Window starts on"
        f"</span><div class='picks'>{days}</div></div>"
        "<div style='margin-top:14px'>"
        + _switch(
            "stopAtWindowEnd",
            s["stopAtWindowEnd"],
            "Stop leasing new tasks at the end of the window",
        )
        + "</div></div>"
        "<div class='panel'><h2 style='margin-top:0'>Transfer notifications</h2>"
        "<div class='grid'><label class='field' style='grid-column:span 2'>"
        "<span>Spool directory</span><input name='spoolDir' "
        f"value='{esc(s['spoolDir'] or '')}' placeholder='/projekt6/ag_maahn/"
        "visss_spool'></label>"
        + _num("realtimeDays", s["realtimeDays"], "Days handled", "days")
        + "</div></div>"
        "<div class='panel'><h2 style='margin-top:0'>Deployments</h2>"
        "<p class='muted'>Live deployments are scheduled unless switched off; "
        "others only when switched on. An empty lookback uses the default.</p>"
        f"{depTable}</div>"
        "<div class='row'><button class='primary'>Save settings</button>"
        "<span class='muted'>The previous version is kept in the state directory "
        "(backups/).</span></div></form>"
    )


async def schedulePage(request, message=None, error=None, yamlText=None):
    import yaml

    ui = request.app[uiApp.UI]
    s = scheduler.loadSchedule(ui)
    now = datetime.datetime.now()
    queue = ui["queues"]["scheduled"]
    os.makedirs(os.path.join(queue, "queue"), exist_ok=True)
    nxt = _nextPass(s, now)
    loop = asyncio.get_running_loop()
    deps = await loop.run_in_executor(None, scheduler.activeDeployments, ui, s)
    form = await loop.run_in_executor(None, _settingsForm, ui, s)
    window = scheduler.inWindow(s, now)
    chips = [
        (
            theme.badge("waiting", "dry run")
            if s["dryRun"]
            else theme.badge("complete", "live")
        )
    ]
    if s["paused"]:
        chips.append(theme.badge("broken", "paused"))
    stopSet = os.path.exists(scheduler.stopFile(queue))
    stat = (
        "<dl class='kv'>"
        f"<dt>Mode</dt><dd>{' '.join(chips)}</dd>"
        f"<dt>Next pass</dt><dd>{f'{nxt:%a %H:%M}' if nxt else 'none'}</dd>"
        f"<dt>Worker window</dt><dd>{esc(s['window']['start'])}–"
        f"{esc(s['window']['end'])}, {'inside' if window else 'outside'} now</dd>"
        f"<dt>Scheduled queue</dt><dd>{reprocess.queueDepth(queue)} task(s)"
        f"{' · STOP set' if stopSet else ''}</dd></dl>"
    )
    rows = []
    for name in deps:
        res = scheduler.lastPassResult(ui, name)
        active = request.app[uiApp.JOBS].active(deployment=name, kind="pass")
        running = (
            f" <a href='/jobs/{active[0]['id']}'>{theme.badge('waiting', 'running')}"
            "</a>"
            if active
            else ""
        )
        rows.append(
            f"<tr><td><a href='/d/{quote(name)}'><b>{esc(name)}</b></a></td>"
            f"<td>{scheduler.lookbackOf(s, name)}</td>"
            f"<td>{esc(passSummary(res))}{running}</td>"
            f"<td><form class='inline' method='post' "
            f"action='/schedule/pass/{quote(name)}'><button class='small'>"
            f"Run pass now</button></form></td></tr>"
        )
    try:
        lines = scheduler.cronLines(ui)
        try:
            current = [l for l in scheduler.currentCron() if scheduler.CRON_TAG in l]
            installed = esc("\n".join(current)) if current else "none"
        except ValueError as e:
            installed = esc(e)
        cron = (
            f"<h3>Installed</h3><pre>{installed}</pre><h3>To install</h3><pre>"
            + esc("\n".join(lines))
            + "</pre><div class='row'>"
            "<form class='inline' method='post' action='/schedule/cron/install' "
            "onsubmit=\"return confirm('Change the crontab of this user?')\">"
            "<button>Install cron lines</button></form>"
            "<form class='inline' method='post' action='/schedule/cron/remove' "
            "onsubmit=\"return confirm('Remove the VISSS lines from the crontab?')\">"
            "<button class='danger'>Remove cron lines</button></form></div>"
        )
    except ValueError as e:
        cron = f"<p class='muted'>{esc(e)}</p>"
    if yamlText is None:
        yamlText = yaml.safe_dump(s, sort_keys=False)
    body = (
        "<h1>Schedule</h1>"
        + uiApp.notice(message)
        + uiApp.notice(error, err=True)
        + "<div class='cards' style='grid-template-columns:repeat(auto-fill,"
        "minmax(420px,1fr));margin-bottom:16px'>"
        f"<div class='card'><div class='card-title'>Now</div>{stat}"
        "<div class='row' style='margin-top:14px'>"
        "<form class='inline' method='post' action='/schedule/pause'>"
        f"<button class='small'>{'Resume' if s['paused'] else 'Pause'}</button>"
        "</form><form class='inline' method='post' action='/schedule/tick'>"
        "<button class='small'>Run scheduler round now</button></form></div></div>"
        "<div class='card'><div class='card-title'>Scheduler log</div>"
        "<pre class='log wrap' style='max-height:220px'>"
        f"{esc(_tail(scheduler.schedulerLog(ui)) or 'empty')}</pre></div></div>"
        "<h2>Scheduled deployments</h2>"
        + (
            "<div class='table'><table><tr><th>deployment</th><th>lookback</th>"
            f"<th>last pass</th><th></th></tr>{''.join(rows)}</table></div>"
            if rows
            else "<div class='panel muted'>No deployment is scheduled.</div>"
        )
        + f"<h2>Settings</h2>{form}"
        "<details style='margin-top:16px'><summary>Edit as YAML (all keys, "
        "per-deployment overrides)</summary>"
        "<form method='post' action='/schedule/yaml' style='margin-top:10px'>"
        f"<textarea class='code' name='text' rows='24'>{esc(yamlText)}</textarea>"
        "<p><button>Save YAML</button></p></form></details>"
        f"<h2>Cron</h2><div class='panel'>{cron}</div>"
    )
    return uiApp.page(request, "Schedule", body, extraHead=theme.EDITOR)


async def scheduleView(request):
    return await schedulePage(request)


def _fromForm(ui, data):
    """Schedule from the settings form."""
    s = scheduler.loadSchedule(ui)
    s["dryRun"] = bool(data.get("dryRun"))
    s["paused"] = bool(data.get("paused"))
    s["stopAtWindowEnd"] = bool(data.get("stopAtWindowEnd"))
    s["passTimes"] = [
        t.strip() for t in data.get("passTimes", "").split(",") if t.strip()
    ]
    for k in [
        "lookback",
        "passGraceHours",
        "maxWorkers",
        "checkEvery",
        "startDelay",
        "realtimeDays",
    ]:
        v = data.get(k, "").strip()
        if not v.isdigit():
            raise ValueError(f"{k} must be a whole number")
        s[k] = int(v)
    s["window"]["start"] = data.get("windowStart", "")[:5]
    s["window"]["end"] = data.get("windowEnd", "")[:5]
    s["window"]["days"] = [d for d in scheduler.WEEKDAYS if d in data.getall("day", [])]
    s["spoolDir"] = data.get("spoolDir", "").strip() or None
    allow, deny = [], []
    for name, live in _allDeployments(ui).items():
        on = bool(data.get(f"dep:{name}"))
        if live and not on:
            deny.append(name)
        if not live and on:
            allow.append(name)
        override = dict(s["deployments"].get(name, {}))
        override.pop("enabled", None)
        lb = data.get(f"lookback:{name}", "").strip()
        if lb:
            if not lb.isdigit():
                raise ValueError(f"lookback of {name} must be a whole number")
            override["lookback"] = int(lb)
        else:
            override.pop("lookback", None)
        if override:
            s["deployments"][name] = override
        else:
            s["deployments"].pop(name, None)
    s["allow"], s["deny"] = allow, deny
    return s


async def scheduleSave(request):
    ui = request.app[uiApp.UI]
    data = await request.post()
    try:
        s = await asyncio.get_running_loop().run_in_executor(None, _fromForm, ui, data)
        scheduler.saveSchedule(ui, s)
    except ValueError as e:
        return await schedulePage(request, error=f"Not saved: {e}")
    return await schedulePage(request, message="Settings saved.")


async def scheduleSaveYaml(request):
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
        return await schedulePage(request, yamlText=text, error=f"Not saved: {e}")
    return await schedulePage(request, message="Settings saved.")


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
        return await schedulePage(request, message="Cron lines installed.")
    except Exception as e:  # noqa: BLE001 - show the reason
        return await schedulePage(request, error=f"Not installed: {e}")


async def cronRemove(request):
    try:
        scheduler.removeCron()
        return await schedulePage(request, message="Cron lines removed.")
    except Exception as e:  # noqa: BLE001 - show the reason
        return await schedulePage(request, error=f"Not removed: {e}")


def routes():
    return [
        web.get("/schedule", scheduleView),
        web.post("/schedule", scheduleSave),
        web.post("/schedule/yaml", scheduleSaveYaml),
        web.post("/schedule/pause", pause),
        web.post("/schedule/tick", runTick),
        web.post("/schedule/pass/{dep}", passNow),
        web.post("/schedule/cron/install", cronInstall),
        web.post("/schedule/cron/remove", cronRemove),
    ]
