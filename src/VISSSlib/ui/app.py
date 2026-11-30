"""aiohttp application: pages for overview, calendar, day, config and jobs."""

import asyncio
import calendar as cal
import datetime
import html
import os
import re
from urllib.parse import quote, urlparse

from aiohttp import web
from loguru import logger as log

from .. import files, status, tools
from . import auth, jobs
from . import settings as uiSettingsModule

UI = web.AppKey("ui", dict)
DEPLOYMENTS = web.AppKey("deployments", object)
STORE = web.AppKey("store", object)
JOBS = web.AppKey("jobs", object)

DAY_RE = re.compile(r"^[0-9]{8}$")
MONTH_RE = re.compile(r"^[0-9]{6}$")

STATE_COLORS = {
    "complete": ("#2e7d32", "#fff"),
    "noinput": ("#d9d9d9", "#333"),
    "nodata": ("#9fb3bf", "#111"),
    "waiting": ("#64b5f6", "#111"),
    "accepted": ("#ba68c8", "#fff"),
    "outdated": ("#fdd835", "#111"),
    "partial": ("#fb8c00", "#111"),
    "missing": ("#e57373", "#111"),
    "broken": ("#8e0000", "#fff"),
    None: ("transparent", "#888"),
}

CSS = """
:root { --bg:#fafafa; --fg:#1b1b1b; --muted:#666; --card:#fff; --line:#ddd;
        --accent:#1565c0; }
@media (prefers-color-scheme: dark) {
  :root { --bg:#161616; --fg:#e8e8e8; --muted:#9a9a9a; --card:#222; --line:#3a3a3a;
          --accent:#64b5f6; } }
* { box-sizing: border-box; }
body { margin:0; font:14px/1.4 system-ui, sans-serif; background:var(--bg);
       color:var(--fg); }
header { display:flex; gap:16px; align-items:center; padding:10px 16px;
         border-bottom:1px solid var(--line); flex-wrap:wrap; }
header .mode { font-size:12px; padding:2px 8px; border-radius:10px;
               border:1px solid var(--line); color:var(--muted); }
main { padding:16px; max-width:1400px; }
a { color:var(--accent); text-decoration:none; } a:hover { text-decoration:underline; }
h1 { font-size:20px; margin:0 0 12px; } h2 { font-size:16px; margin:20px 0 8px; }
.cards { display:grid; grid-template-columns:repeat(auto-fill,minmax(320px,1fr));
         gap:12px; }
.card { background:var(--card); border:1px solid var(--line); border-radius:8px;
        padding:12px; }
.muted { color:var(--muted); }
table { border-collapse:collapse; }
td, th { padding:3px 6px; border-bottom:1px solid var(--line); text-align:left;
         vertical-align:top; }
.cal td, .cal th { padding:0; border:none; }
.cal th.lvl { writing-mode:vertical-rl; transform:rotate(180deg); font-weight:normal;
              font-size:11px; padding:4px 1px; white-space:nowrap; }
.cal td.day { padding:0 8px 0 0; font-variant-numeric:tabular-nums; white-space:nowrap; }
.cal a.cell { display:block; width:18px; height:16px; margin:1px;
              border:1px solid var(--line); border-radius:2px; }
.badge { display:inline-block; padding:1px 6px; border-radius:8px; font-size:12px; }
.legend span { margin-right:6px; }
pre { background:var(--card); border:1px solid var(--line); padding:8px;
      overflow:auto; max-height:70vh; font-size:12px; }
button, input, select { font:inherit; }
form.inline { display:inline; }
.scroll { overflow-x:auto; }
img.ql { max-width:100%; border:1px solid var(--line); margin:4px 0 12px; }
.err { color:#c62828; }
"""


def esc(x):
    return html.escape("" if x is None else str(x))


def badge(state):
    bg, fg = STATE_COLORS.get(state, STATE_COLORS[None])
    return f'<span class="badge" style="background:{bg};color:{fg}">{esc(state)}</span>'


def fmtTime(ts):
    if ts is None or ts != ts:
        return ""
    return datetime.datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M")


class Deployments:
    """Deployment settings files, read with tools.readSettings and cached."""

    def __init__(self, uiSettings, extra=None):
        self.uiSettings = uiSettings
        self.extra = extra or {}
        self._cache = {}

    def paths(self):
        out = uiSettingsModule.findConfigs(self.uiSettings)
        out.update(self.extra)
        return dict(sorted(out.items()))

    def path(self, name):
        paths = self.paths()
        if name not in paths:
            raise web.HTTPNotFound(text=f"unknown deployment {name}")
        return paths[name]

    def config(self, name):
        path = self.path(name)
        mtime = os.path.getmtime(path)
        if name not in self._cache or self._cache[name][0] != mtime:
            self._cache[name] = (mtime, tools.readSettings(path))
        return self._cache[name][1]


def recentRange(config, nDays):
    """Last ``nDays`` days of a deployment (ending today if it is live)."""
    end = datetime.date.today() if str(config.end) == "today" else _toDate(config.end)
    start = end - datetime.timedelta(days=nDays - 1)
    first = _toDate(config.start)
    if first is not None:
        start = max(start, first)
    return start, end


def page(request, title, body):
    ui = request.app[UI]
    nav = (
        '<a href="/">Overview</a> <a href="/jobs">Jobs</a> <a href="/queues">Queues</a>'
        ' <a href="/schedule">Schedule</a>'
    )
    if ui["auth"]:
        nav += ' <a href="/logout">Log out</a>'
    text = (
        f"<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        f"<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>{esc(title)} - VISSS</title><style>{CSS}</style></head><body>"
        f"<header><b>VISSS processing</b> {nav}"
        f"<span class='mode'>{esc(ui['mode'])} mode</span></header>"
        f"<main>{body}</main></body></html>"
    )
    return web.Response(text=text, content_type="text/html")


def statusCommand(request, name, case):
    ui = request.app[UI]
    return [
        ui["python"],
        "-m",
        "VISSSlib",
        "status",
        request.app[DEPLOYMENTS].path(name),
        str(case),
        "--db",
        request.app[STORE].path,
    ]


def submitStatusJob(request, name, case):
    jm = request.app[JOBS]
    running = jm.active(deployment=name, kind="status")
    if running:
        return running[0]
    return jm.submit(
        f"status {name} {case}",
        statusCommand(request, name, case),
        deployment=name,
        kind="status",
        executor="local",  # status scans only read files, never on SLURM
    )


def legend():
    return (
        "<p class='legend'>" + "".join(badge(s) + " " for s in status.STATES) + "</p>"
    )


# --------------------------------------------------------------------------
# pages
# --------------------------------------------------------------------------


async def overview(request):
    ui = request.app[UI]
    deps = request.app[DEPLOYMENTS]
    store = request.app[STORE]
    scanned = store.deployments().set_index("deployment")
    cards = []
    for name in deps.paths():
        try:
            config = deps.config(name)
        except Exception as e:  # noqa: BLE001 - show broken configs
            cards.append(
                f"<div class='card'><b>{esc(name)}</b><p class='err'>"
                f"cannot read settings: {esc(e)}</p></div>"
            )
            continue
        start, end = recentRange(config, ui["statusDays"])
        case = f"{start:%Y%m%d}-{end:%Y%m%d}"
        df = store.read(name, start=f"{start:%Y%m%d}", end=f"{end:%Y%m%d}")
        info = []
        if name in scanned.index:
            info.append(f"last scan {fmtTime(scanned.loc[name, 'scanned'])}")
        else:
            info.append("not scanned yet")
        if len(df) > 0:
            counts = df.state.value_counts()
            probs = [
                f"{badge(s)} {counts[s]}" for s in status.PROBLEM_STATES if s in counts
            ]
            info.append(
                f"last {ui['statusDays']} days: "
                + (" ".join(probs) if probs else badge("complete") + " no problems")
            )
            for lvl in ["level1detect", "allDone"]:
                d = df[(df.level == lvl) & (df.camera == "leader")]
                d = d[d.state == "complete"]
                if len(d):
                    info.append(f"{lvl} complete until {d.day.max()}")
        from . import schedule as scheduleUi
        from .. import scheduler

        lastPass = scheduler.lastPassResult(ui, name)
        if lastPass is not None:
            info.append(esc(scheduleUi.passSummary(lastPass)))
        active = request.app[JOBS].active(deployment=name)
        if active:
            info.append(f"{len(active)} job(s) running")
        live = " (live)" if str(config.end) == "today" else ""
        cards.append(
            f"<div class='card'><b><a href='/d/{quote(name)}'>{esc(name)}</a></b>"
            f"<div class='muted'>{esc(config.get('name', ''))}, "
            f"{esc(config.start)} – {esc(config.end)}{live}</div>"
            + "".join(f"<div>{i}</div>" for i in info)
            + f"<div><a href='/d/{quote(name)}/align'>Camera alignment</a></div>"
            + f"<form class='inline' method='post' action='/d/{quote(name)}/refresh'>"
            f"<input type='hidden' name='case' value='{case}'>"
            f"<button>Refresh status (last {ui['statusDays']} days)</button></form>"
            f"</div>"
        )
    if not cards:
        cards.append(
            "<p>No deployments found. Set <code>configs</code> in the UI "
            "settings or start with <code>--config settings.yaml</code>.</p>"
        )
    body = f"<h1>Overview</h1><div class='cards'>{''.join(cards)}</div>"
    return page(request, "Overview", body)


def _monthRange(month, config):
    year, mon = int(month[:4]), int(month[4:])
    first = datetime.date(year, mon, 1)
    last = datetime.date(year, mon, cal.monthrange(year, mon)[1])
    start = _toDate(config.start)
    end = datetime.date.today() if str(config.end) == "today" else _toDate(config.end)
    return max(first, start or first), min(last, end or last)


def _toDate(x):
    if x is None:
        return None
    return datetime.datetime.strptime(str(x)[:10], "%Y-%m-%d").date()


def _shiftMonth(month, n):
    y, m = int(month[:4]), int(month[4:]) + n
    y, m = y + (m - 1) // 12, (m - 1) % 12 + 1
    return f"{y:04d}{m:02d}"


async def calendarView(request):
    name = request.match_info["dep"]
    deps = request.app[DEPLOYMENTS]
    config = deps.config(name)
    month = request.query.get("month")
    if month is None:
        end = (
            datetime.date.today() if str(config.end) == "today" else _toDate(config.end)
        )
        month = end.strftime("%Y%m")
    if not MONTH_RE.match(month):
        raise web.HTTPBadRequest(text="month must be YYYYMM")
    first, last = _monthRange(month, config)
    levels = status.statusLevels(config)
    cols = [(l, c) for l in levels for c in status.camerasForLevel(l, config)]

    df = request.app[STORE].read(
        name, start=first.strftime("%Y%m%d"), end=last.strftime("%Y%m%d")
    )
    cells = {(r.day, r.level, r.camera): r for r in df.itertuples()}

    head = "".join(
        f"<th class='lvl'>{esc(l)} {'L' if c == 'leader' else 'F'}</th>"
        for l, c in cols
    )
    rows = []
    d = first
    while d <= last:
        day = d.strftime("%Y%m%d")
        tds = []
        for l, c in cols:
            r = cells.get((day, l, c))
            st = r.state if r is not None else None
            bg, _ = STATE_COLORS.get(st, STATE_COLORS[None])
            tip = f"{l} {c}: {st or 'not scanned'}"
            if r is not None and r.reason:
                tip += f" - {r.reason[:300]}"
            tds.append(
                f"<td><a class='cell' style='background:{bg}' title='{esc(tip)}' "
                f"href='/d/{quote(name)}/day/{day}'></a></td>"
            )
        rows.append(
            f"<tr><td class='day'><a href='/d/{quote(name)}/day/{day}'>"
            f"{d:%Y-%m-%d %a}</a></td>{''.join(tds)}</tr>"
        )
        d += datetime.timedelta(days=1)

    nav = (
        f"<a href='?month={_shiftMonth(month, -1)}'>&larr; previous</a> "
        f"<b>{month[:4]}-{month[4:]}</b> "
        f"<a href='?month={_shiftMonth(month, 1)}'>next &rarr;</a>"
    )
    case = f"{first:%Y%m%d}-{last:%Y%m%d}"
    body = (
        f"<h1>{esc(name)}</h1>"
        f"<p><a href='/d/{quote(name)}/config'>Settings</a> · "
        f"<a href='/d/{quote(name)}/align'>Camera alignment</a> · "
        f"<a href='/d/{quote(name)}/reprocess?start={first:%Y%m%d}&end={last:%Y%m%d}'>"
        f"Reprocess</a></p>"
        f"<p>{nav} "
        f"<form class='inline' method='post' action='/d/{quote(name)}/refresh'>"
        f"<input type='hidden' name='case' value='{case}'>"
        f"<button>Refresh status of this month</button></form></p>"
        f"{legend()}"
        f"<div class='scroll'><table class='cal'><tr><th></th>{head}</tr>"
        f"{''.join(rows)}</table></div>"
    )
    return page(request, name, body)


async def refresh(request):
    name = request.match_info["dep"]
    request.app[DEPLOYMENTS].path(name)
    data = await request.post()
    case = data.get("case", "")
    if not re.fullmatch(r"[0-9]{1,4}|[0-9]{8}(-[0-9]{8})?", case):
        raise web.HTTPBadRequest(text="bad case")
    job = submitStatusJob(request, name, case)
    raise web.HTTPSeeOther(f"/jobs/{job['id']}")


def _dayData(config, day, store, name):
    rows = status.dayStatus(config, day)
    import pandas as pd

    store.write(name, pd.DataFrame(rows))
    fileLists = {}
    quicklooks = []
    for camera in ["leader", "follower"]:
        ff = files.FindFiles(day, camera, config)
        for r in rows:
            if r["camera"] == camera:
                fileLists[(r["level"], camera)] = ff.listFilesExt(r["level"])
        for level, path in ff.quicklook.items():
            if level in files.quicklookLevelsComb and camera != "leader":
                continue
            if os.path.isfile(path):
                quicklooks.append((level, camera, path))
    return rows, fileLists, quicklooks


async def dayView(request):
    name = request.match_info["dep"]
    day = request.match_info["day"]
    if not DAY_RE.match(day):
        raise web.HTTPNotFound()
    config = request.app[DEPLOYMENTS].config(name)
    rows, fileLists, quicklooks = await asyncio.get_running_loop().run_in_executor(
        None, _dayData, config, day, request.app[STORE], name
    )
    from . import process

    rpLinks, qlButton = process.dayButtons(name, day, config)
    trs = []
    for r in rows:
        fl = fileLists.get((r["level"], r["camera"]), [])
        details = ""
        if fl:
            details = (
                f"<details><summary>{len(fl)} file(s)</summary><pre>"
                + esc("\n".join(fl))
                + "</pre></details>"
            )
        trs.append(
            f"<tr><td>{esc(r['level'])}</td><td>{esc(r['camera'])}</td>"
            f"<td>{badge(r['state'])}</td><td>{r['nReal']}</td>"
            f"<td>{r['nNoData']}</td><td>{r['nBroken']}</td>"
            f"<td>{r['nMissing']}</td><td>{fmtTime(r['newest'])}</td>"
            f"<td>{esc(r['reason'])}{details}</td>"
            f"<td><a href='{esc(rpLinks[r['level']])}' title='reprocess this "
            f"level and its children'>reprocess</a></td></tr>"
        )
    qls = []
    for level, camera, path in quicklooks:
        url = f"/d/{quote(name)}/ql/{day}/{quote(level)}/{camera}"
        if path.endswith(".html"):
            qls.append(f"<p><a href='{url}'>{esc(level)} {camera} (html)</a></p>")
        else:
            qls.append(
                f"<h3>{esc(level)} {camera}</h3>"
                f"<a href='{url}'><img class='ql' loading='lazy' src='{url}'></a>"
            )
    d = datetime.datetime.strptime(day, "%Y%m%d")
    prev = (d - datetime.timedelta(days=1)).strftime("%Y%m%d")
    nxt = (d + datetime.timedelta(days=1)).strftime("%Y%m%d")
    body = (
        f"<h1><a href='/d/{quote(name)}?month={day[:6]}'>{esc(name)}</a> "
        f"{d:%Y-%m-%d}</h1>"
        f"<p><a href='{prev}'>&larr; {prev}</a> <a href='{nxt}'>{nxt} &rarr;</a></p>"
        f"<div class='scroll'><table><tr><th>level</th><th>camera</th>"
        f"<th>state</th><th>files</th><th>nodata</th><th>broken</th>"
        f"<th>missing</th><th>newest</th><th>details</th><th></th></tr>"
        f"{''.join(trs)}</table></div><h2>Quicklooks {qlButton}</h2>"
        + ("".join(qls) or "<p class='muted'>none</p>")
    )
    return page(request, f"{name} {day}", body)


async def quicklook(request):
    name = request.match_info["dep"]
    day = request.match_info["day"]
    level = request.match_info["level"]
    camera = request.match_info["camera"]
    if not DAY_RE.match(day) or camera not in ["leader", "follower"]:
        raise web.HTTPNotFound()
    config = request.app[DEPLOYMENTS].config(name)
    ff = files.FindFiles(day, camera, config)
    if level not in ff.quicklook:
        raise web.HTTPNotFound()
    path = ff.quicklook[level]
    if not os.path.isfile(path):
        raise web.HTTPNotFound()
    return web.FileResponse(path)


def _validate(path):
    """Read a settings file and collect warnings and errors."""
    messages = []
    sink = log.add(lambda m: messages.append(str(m).strip()), level="WARNING")
    try:
        tools.readSettings(path)
        ok = True
    except Exception as e:  # noqa: BLE001 - report any error
        messages.append(f"ERROR: {type(e).__name__}: {e}")
        ok = False
    finally:
        log.remove(sink)
    return ok, messages


async def configView(request):
    name = request.match_info["dep"]
    path = request.app[DEPLOYMENTS].path(name)
    with open(path) as f:
        text = f.read()
    ok, messages = await asyncio.get_running_loop().run_in_executor(
        None, _validate, path
    )
    res = (
        "<p>"
        + badge("complete" if ok else "broken")
        + " "
        + ("valid" if ok else "invalid")
        + "</p>"
    )
    if messages:
        res += "<pre>" + esc("\n".join(messages)) + "</pre>"
    ki = status.knownIssuesFile(tools.DictNoDefault({"filename": path}))
    kiText = "<p class='muted'>no knownIssues file</p>"
    if ki and os.path.isfile(ki):
        with open(ki) as f:
            kiText = f"<pre>{esc(f.read())}</pre>"
    body = (
        f"<h1><a href='/d/{quote(name)}'>{esc(name)}</a> settings</h1>"
        + (
            f"<p><b>{esc(request.query['msg'])}</b></p>"
            if request.query.get("msg")
            else ""
        )
        + f"<p class='muted'>{esc(path)}</p><h2>Validation</h2>{res}"
        f"<h2>File <a href='/d/{quote(name)}/config/settings'>edit</a></h2>"
        f"<pre>{esc(text)}</pre>"
        f"<h2>Known issues <a href='/d/{quote(name)}/config/knownIssues'>edit</a>"
        f"</h2><p class='muted'>{esc(ki)}</p>{kiText}"
    )
    return page(request, f"{name} settings", body)


async def jobList(request):
    jl = request.app[JOBS].list()
    trs = "".join(
        f"<tr><td><a href='/jobs/{j['id']}'>{j['id']}</a></td>"
        f"<td>{esc(j['name'])}</td><td>{esc(j['executor'])}</td>"
        f"<td>{esc(j['state'])}</td></tr>"
        for j in jl
    )
    body = (
        "<h1>Jobs</h1><table><tr><th>id</th><th>job</th><th>runs on</th>"
        f"<th>state</th></tr>{trs}</table>"
    )
    return page(request, "Jobs", body)


async def jobView(request):
    jm = request.app[JOBS]
    try:
        job = jm.get(request.match_info["id"])
    except (KeyError, FileNotFoundError):
        raise web.HTTPNotFound()
    final = job["state"] in jobs.FINAL
    cancel = ""
    if not final:
        warn = " This runs scancel." if job["executor"] == "slurm" else ""
        cancel = (
            f"<form class='inline' method='post' action='/jobs/{job['id']}/cancel' "
            f"onsubmit=\"return confirm('Stop this job?{warn}')\">"
            f"<button>Stop</button></form>"
        )
    body = (
        f"<h1>Job {esc(job['name'])}</h1>"
        f"<p>{esc(job['state'])} on {esc(job['executor'])}"
        f" (handle {esc(job['handle'])}), started {esc(job['created'])} {cancel}</p>"
        f"<p class='muted'><code>{esc(' '.join(job['argv']))}</code></p>"
        + (
            f"<p><a href='{esc(job['link'])}'><b>Show result</b></a></p>"
            if job.get("link") and job["state"] == "done"
            else ""
        )
        + f"<pre id='log'>{esc(jm.tail(job['id']))}</pre>"
    )
    if not final:
        body += "<script>setTimeout(()=>location.reload(),5000)</script>"
    if job.get("deployment"):
        body += (
            f"<p><a href='/d/{quote(job['deployment'])}'>back to "
            f"{esc(job['deployment'])}</a></p>"
        )
    return page(request, "Job", body)


async def jobCancel(request):
    try:
        request.app[JOBS].cancel(request.match_info["id"])
    except (KeyError, FileNotFoundError):
        raise web.HTTPNotFound()
    raise web.HTTPSeeOther(f"/jobs/{request.match_info['id']}")


async def loginForm(request, error=""):
    ui = request.app[UI]
    if not os.path.isfile(os.path.join(ui["stateDir"], "ui_password")):
        error = "No password set. Run: python -m VISSSlib ui --set-password"
    body = (
        "<h1>Log in</h1>"
        + (f"<p class='err'>{esc(error)}</p>" if error else "")
        + "<form method='post' action='/login'><input type='password' "
        "name='password' autofocus> <button>Log in</button></form>"
    )
    return page(request, "Log in", body)


async def login(request):
    ui = request.app[UI]
    data = await request.post()
    if not auth.checkPassword(ui["stateDir"], data.get("password", "")):
        return await loginForm(request, "wrong password")
    resp = web.HTTPSeeOther("/")
    resp.set_cookie(
        auth.COOKIE,
        auth.makeToken(ui["stateDir"]),
        max_age=auth.MAX_AGE,
        httponly=True,
        samesite="Strict",
    )
    raise resp


async def logout(request):
    resp = web.HTTPSeeOther("/login")
    resp.del_cookie(auth.COOKIE)
    raise resp


@web.middleware
async def guard(request, handler):
    ui = request.app[UI]
    if request.method == "POST":
        # reject cross-site form posts
        origin = request.headers.get("Origin") or request.headers.get("Referer")
        if origin and urlparse(origin).netloc != request.host:
            raise web.HTTPForbidden(text="cross-site request")
    if ui["auth"] and request.path not in ["/login"]:
        if not auth.checkToken(ui["stateDir"], request.cookies.get(auth.COOKIE)):
            raise web.HTTPSeeOther("/login")
    return await handler(request)


def createApp(uiSettings, extraConfigs=None):
    """
    Build the aiohttp application.

    Parameters
    ----------
    uiSettings : dict
        See :func:`VISSSlib.ui.settings.load`.
    extraConfigs : dict, optional
        Additional deployments, name -> settings file.

    Returns
    -------
    aiohttp.web.Application
    """
    os.makedirs(uiSettings["stateDir"], exist_ok=True)
    app = web.Application(middlewares=[guard])
    app[UI] = uiSettings
    app[DEPLOYMENTS] = Deployments(uiSettings, extraConfigs)
    app[STORE] = status.StatusStore(
        os.path.join(uiSettings["stateDir"], "status.sqlite")
    )
    app[JOBS] = jobs.JobManager(uiSettings)
    app.add_routes(
        [
            web.get("/", overview),
            web.get("/d/{dep}", calendarView),
            web.post("/d/{dep}/refresh", refresh),
            web.get("/d/{dep}/day/{day}", dayView),
            web.get("/d/{dep}/config", configView),
            web.get("/d/{dep}/ql/{day}/{level}/{camera}", quicklook),
            web.get("/jobs", jobList),
            web.get("/jobs/{id}", jobView),
            web.post("/jobs/{id}/cancel", jobCancel),
            web.get("/login", loginForm),
            web.post("/login", login),
            web.get("/logout", logout),
        ]
    )
    from . import align, configedit, process, schedule

    app.add_routes(align.routes())
    app.add_routes(configedit.routes())
    app.add_routes(process.routes())
    app.add_routes(schedule.routes())
    return app


def main(args):
    """Entry point of ``python -m VISSSlib ui``."""
    import getpass

    extra = {}
    for c in args.config or []:
        extra[os.path.splitext(os.path.basename(c))[0]] = os.path.abspath(c)
    ui = uiSettingsModule.load(
        args.ui_settings, host=args.host, port=args.port, mode=args.mode
    )
    if args.set_password:
        pw = getpass.getpass("New UI password: ")
        if pw != getpass.getpass("Repeat: "):
            raise SystemExit("passwords differ")
        auth.setPassword(ui["stateDir"], pw)
        print(f"password stored in {ui['stateDir']}")
        return
    if not ui["auth"] and ui["host"] not in ["127.0.0.1", "localhost", "::1"]:
        log.warning(
            f"UI listens on {ui['host']} without login; set auth: true in the UI "
            "settings"
        )
    app = createApp(ui, extra)
    web.run_app(app, host=ui["host"], port=int(ui["port"]))
