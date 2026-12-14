"""aiohttp application: pages for overview, calendar, day, config and jobs."""

import asyncio
import datetime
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
THROTTLE = web.AppKey("throttle", object)

DAY_RE = re.compile(r"^[0-9]{8}$")
MONTH_RE = re.compile(r"^[0-9]{6}$")

from .theme import STATE_COLORS, badge, esc  # noqa: E402,F401 - used by pages
from . import theme  # noqa: E402

JOB_STATE_BADGES = {
    "done": "complete",
    "failed": "broken",
    "running": "waiting",
    "queued": "noinput",
    "lost": "missing",
    "cancelled": "noinput",
}


def jobBadge(state):
    return badge(JOB_STATE_BADGES.get(state), state)


def crumbs(*items):
    """Breadcrumbs from (label, href) pairs; the last may have href None."""
    parts = [
        f"<a href='{href}'>{esc(label)}</a>" if href else esc(label)
        for label, href in items
    ]
    return f"<div class='crumbs'>{' / '.join(parts)}</div>"


def notice(msg, err=False):
    return f"<div class='notice{' err' if err else ''}'>{esc(msg)}</div>" if msg else ""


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


def hiddenFile(uiSettings):
    """File with the deployments hidden on the overview."""
    return os.path.join(uiSettings["stateDir"], "overview.yaml")


def loadHidden(uiSettings):
    """Names of the deployments hidden on the overview."""
    import yaml

    try:
        with open(hiddenFile(uiSettings)) as f:
            data = yaml.safe_load(f) or {}
    except FileNotFoundError:
        return set()
    return set(str(n) for n in data.get("hidden", []) or [])


def saveHidden(uiSettings, names):
    import yaml

    path = hiddenFile(uiSettings)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        yaml.safe_dump({"hidden": sorted(names)}, f)
    os.replace(tmp, path)


def overviewOrder(entries):
    """
    Order of the overview: live deployments first, then the others (also
    those whose settings cannot be read), each by name.

    Parameters
    ----------
    entries : list of (name, config or None)
    """

    def key(e):
        name, config = e
        live = config is not None and str(config.end) == "today"
        return (not live, name)

    return sorted(entries, key=key)


def recentRange(config, nDays):
    """Last ``nDays`` days of a deployment (ending today if it is live)."""
    end = datetime.date.today() if str(config.end) == "today" else _toDate(config.end)
    start = end - datetime.timedelta(days=nDays - 1)
    first = _toDate(config.start)
    if first is not None:
        start = max(start, first)
    return start, end


def page(request, title, body, extraHead=""):
    ui = request.app[UI]
    text = theme.frame(request.path, title, body, ui["mode"], ui["auth"], extraHead)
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
        "<div class='legend'>" + "".join(badge(st) for st in status.STATES) + "</div>"
    )


def worstState(states):
    """Most severe of several states (None if empty)."""
    states = [st for st in states if st in status.STATES]
    if not states:
        return None
    return max(states, key=status.STATES.index)


# --------------------------------------------------------------------------
# pages
# --------------------------------------------------------------------------


async def overview(request):
    from .. import scheduler
    from . import schedule as scheduleUi

    ui = request.app[UI]
    deps = request.app[DEPLOYMENTS]
    store = request.app[STORE]
    scanned = store.deployments().set_index("deployment")
    hidden = loadHidden(ui)
    entries, errors = [], {}
    for name in deps.paths():
        try:
            entries.append((name, deps.config(name)))
        except Exception as e:  # noqa: BLE001 - show broken configs
            entries.append((name, None))
            errors[name] = e
    entries = overviewOrder(entries)
    hiddenNames = [n for n, _ in entries if n in hidden]
    cards = []
    for name, config in entries:
        if name in hidden:
            continue
        qn = quote(name)
        hideBtn = (
            f"<form class='inline' method='post' action='/d/{qn}/hide'>"
            f"<button class='small' title='Do not show on the overview'>"
            f"Hide</button></form>"
        )
        if config is None:
            cards.append(
                f"<div class='card'><div class='card-title'>{esc(name)}</div>"
                f"<p class='err'>cannot read settings: {esc(errors[name])}</p>"
                f"<div class='row'>{hideBtn}</div></div>"
            )
            continue
        live = str(config.end) == "today"
        start, end = recentRange(config, ui["statusDays"])
        case = f"{start:%Y%m%d}-{end:%Y%m%d}"
        df = store.read(name, start=f"{start:%Y%m%d}", end=f"{end:%Y%m%d}")

        # one cell per day: the worst state of all levels
        byDay = df.groupby("day").state.apply(list).to_dict() if len(df) else {}
        cells = []
        d = start
        while d <= end:
            day = f"{d:%Y%m%d}"
            st = worstState(byDay.get(day, []))
            bg = STATE_COLORS[st][0] if st else "var(--surface2)"
            cells.append(
                f"<a href='/d/{qn}/day/{day}' style='background:{bg}' "
                f"title='{d:%Y-%m-%d}: {st or 'not scanned'}'></a>"
            )
            d += datetime.timedelta(days=1)

        kv = []
        kv.append(
            (
                "Last scan",
                (
                    fmtTime(scanned.loc[name, "scanned"])
                    if name in scanned.index
                    else "never"
                ),
            )
        )
        if len(df):
            counts = df.state.value_counts()
            probs = [
                f"{badge(st)} {counts[st]}"
                for st in status.PROBLEM_STATES
                if st in counts
            ]
            kv.append(("Problems", " ".join(probs) or badge("complete", "none")))
            for lvl in ["level1detect", "allDone"]:
                dd = df[(df.level == lvl) & (df.camera == "leader")]
                dd = dd[dd.state == "complete"]
                if len(dd):
                    last = dd.day.max()
                    kv.append(
                        (lvl, f"complete until {last[:4]}-{last[4:6]}-{last[6:]}")
                    )
        lastPass = scheduler.lastPassResult(ui, name)
        if lastPass is not None:
            kv.append(("Last pass", esc(scheduleUi.passSummary(lastPass, short=True))))
        active = request.app[JOBS].active(deployment=name)
        if active:
            kv.append(("Jobs", f"<a href='/jobs'>{len(active)} running</a>"))
        kvHtml = "".join(f"<dt>{esc(k)}</dt><dd>{v}</dd>" for k, v in kv)
        cards.append(
            f"<div class='card'><div class='card-title'>"
            f"<span class='dot{'' if live else ' off'}' title="
            f"'{'live' if live else 'ended'}'></span>"
            f"<a href='/d/{qn}'>{esc(name)}</a></div>"
            f"<div class='meta'>{esc(config.get('name', ''))} · "
            f"{esc(config.start)} – {esc('live' if live else config.end)}</div>"
            f"<div class='strip' title='last {ui['statusDays']} days'>"
            f"{''.join(cells)}</div><dl class='kv'>{kvHtml}</dl>"
            f"<div class='row' style='margin-top:14px'>"
            f"<a class='btn small' href='/d/{qn}'>Calendar</a>"
            f"<a class='btn small' href='/d/{qn}/align'>Camera alignment</a>"
            f"<form class='inline' method='post' action='/d/{qn}/refresh'>"
            f"<input type='hidden' name='case' value='{case}'>"
            f"<button class='small'>Refresh status</button></form>"
            f"<span class='spacer' style='flex:1'></span>{hideBtn}</div></div>"
        )
    if not cards and not hiddenNames:
        cards.append(
            "<div class='panel'>No deployments found. Set <code>configs</code> in "
            "the UI settings or start with <code>--config settings.yaml</code>."
            "</div>"
        )
    body = (
        "<h1>Deployments</h1>"
        f"<p class='muted'>Status of the last {ui['statusDays']} days per "
        "deployment; each bar is one day (worst state of all levels).</p>"
        f"{legend()}<div class='cards'>{''.join(cards)}</div>"
        f"{_hiddenList(hiddenNames)}"
    )
    return page(request, "Overview", body)


def _hiddenList(names):
    """Collapsed list of hidden deployments with a Show button each."""
    if not names:
        return ""
    rows = "".join(
        f"<li class='row' style='gap:8px;margin:4px 0'>"
        f"<a href='/d/{quote(n)}'>{esc(n)}</a>"
        f"<form class='inline' method='post' action='/d/{quote(n)}/show'>"
        f"<button class='small'>Show</button></form></li>"
        for n in names
    )
    return (
        f"<details class='panel' style='margin-top:18px'><summary>"
        f"Hidden deployments ({len(names)})</summary>"
        f"<ul style='list-style:none;padding:0'>{rows}</ul></details>"
    )


async def setHidden(request):
    """Hide or show a deployment on the overview (/d/{dep}/hide|show)."""
    name = request.match_info["dep"]
    request.app[DEPLOYMENTS].path(name)  # 404 for unknown names
    ui = request.app[UI]
    hidden = loadHidden(ui)
    if request.path.endswith("/hide"):
        hidden.add(name)
    else:
        hidden.discard(name)
    saveHidden(ui, hidden)
    raise web.HTTPSeeOther("/")


def _toDate(x):
    if x is None:
        return None
    return datetime.datetime.strptime(str(x)[:10], "%Y-%m-%d").date()


def _deploymentDays(config):
    """First and last day of a deployment (last: today if it is live)."""
    start = _toDate(config.start)
    end = datetime.date.today() if str(config.end) == "today" else _toDate(config.end)
    return start, end


def _fullCase(config):
    """Case covering the whole deployment, start to end (or today)."""
    start, end = _deploymentDays(config)
    return f"{start:%Y%m%d}-{end:%Y%m%d}"


async def calendarView(request):
    """
    All days of a deployment (newest first) x levels and cameras, from the
    status snapshot, with a header row per month (anchor ``#mYYYYMM``).
    """
    name = request.match_info["dep"]
    deps = request.app[DEPLOYMENTS]
    config = deps.config(name)
    qn = quote(name)
    month = request.query.get("month")
    if month is not None:
        # old month links: jump to that month
        if not MONTH_RE.match(month):
            raise web.HTTPBadRequest(text="month must be YYYYMM")
        raise web.HTTPFound(f"/d/{qn}#m{month}")
    first, last = _deploymentDays(config)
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
    d = last
    month = None
    while d >= first:
        if d.strftime("%Y%m") != month:
            month = d.strftime("%Y%m")
            rows.append(
                f"<tr class='mon' id='m{month}'><td colspan='{len(cols) + 1}'>"
                f"{d:%B %Y}</td></tr>"
            )
        day = d.strftime("%Y%m%d")
        tds = []
        for l, c in cols:
            r = cells.get((day, l, c))
            st = r.state if r is not None else None
            tip = f"{l} {c}: {st or 'not scanned'}"
            if r is not None and r.reason:
                tip += f" - {r.reason[:300]}"
            tds.append(f"<td class='c s-{st or 'none'}' title='{esc(tip)}'></td>")
        we = " we" if d.weekday() >= 5 else ""
        rows.append(
            f"<tr class='day' data-day='{day}'><td class='day{we}'>"
            f"<a href='/d/{qn}/day/{day}'>{d:%a %d}</a></td>{''.join(tds)}</tr>"
        )
        d -= datetime.timedelta(days=1)

    ui = request.app[UI]
    recent = (
        f"{max(first, last - datetime.timedelta(days=ui['statusDays'] - 1)):%Y%m%d}"
    )
    recentCase = f"{recent}-{last:%Y%m%d}"
    fullCase = _fullCase(config)
    body = (
        crumbs(("Overview", "/"), (name, None)) + f"<h1>{esc(name)}</h1>"
        f"<div class='row' style='margin-bottom:14px'>"
        f"<form class='inline' method='post' action='/d/{qn}/refresh'>"
        f"<input type='hidden' name='case' value='{recentCase}'>"
        f"<button class='small primary'>Refresh last {ui['statusDays']} days"
        f"</button></form>"
        f"<form class='inline' method='post' action='/d/{qn}/refresh'>"
        f"<input type='hidden' name='case' value='{fullCase}'>"
        f"<button class='small' title='Scan every day of the deployment "
        f"({fullCase}); can take a while'>Refresh all</button></form>"
        f"<span class='spacer' style='flex:1'></span>"
        f"<a class='btn small' href='/d/{qn}/reprocess'>Reprocess</a>"
        f"<a class='btn small' href='/d/{qn}/align'>Camera alignment</a>"
        f"<a class='btn small' href='/d/{qn}/config'>Settings</a></div>"
        f"{legend()}"
        f"<div class='panel calwrap'><table class='cal all'><thead><tr><th></th>"
        f"{head}</tr></thead><tbody id='cal'>{''.join(rows)}</tbody></table></div>"
        # a click anywhere in a day row opens the day
        "<script>document.getElementById('cal').addEventListener('click',e=>{"
        "const tr=e.target.closest('tr.day');if(tr&&e.target.tagName!=='A')"
        f"location.href='/d/{qn}/day/'+tr.dataset.day}});"
        # jump to #mYYYYMM inside the scrolling panel
        "if(location.hash){const m=document.getElementById(location.hash.slice(1));"
        "if(m)m.scrollIntoView({block:'start'})}</script>"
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
    # by product (in processing order), then camera
    order = files.quicklookLevelsSep + files.quicklookLevelsComb
    quicklooks.sort(
        key=lambda q: (order.index(q[0]) if q[0] in order else len(order), q[1])
    )
    return rows, fileLists, quicklooks, status.level0Summary(config, day)


def _fmtBytes(n):
    for unit in ["B", "kB", "MB", "GB"]:
        if n < 1000 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1000


def level0Table(l0, snapshots=()):
    """
    Table of what each camera recorded (level0) on a day.

    ``l0`` is the result of :func:`status.level0Summary`, ``snapshots`` the
    cameras that have a level0 quicklook on the page.
    """
    trs = []
    for r in l0:
        frames = "&ndash;" if r["nFrames"] is None else f"{r['nFrames']:,}"
        perHour = (
            "&ndash;" if r["framesPerHour"] is None else f"{r['framesPerHour']:,.0f}"
        )
        events = r["events"]
        ev = esc(", ".join(events[:6]))
        if len(events) > 6:
            ev += f" ... ({len(events)})"
        snap = ""
        if r["camera"] in snapshots:
            snap = (
                f"<a class='btn small' href='#ql-level0-{r['camera']}' "
                f"title='snapshot of each hour'>Snapshots</a>"
            )
        trs.append(
            f"<tr><td>{esc(r['camera'])}</td>"
            f"<td>{r['nTxt']} / {r['nVideo']} / {r['nJpg']}</td>"
            f"<td>{_fmtBytes(r['videoBytes'])}</td><td>{frames}</td>"
            f"<td>{perHour}</td><td>{esc(', '.join(r['gaps'])) or '&ndash;'}</td>"
            f"<td>{ev or '&ndash;'}</td><td>{esc(r['hint'])}</td>"
            f"<td>{snap}</td></tr>"
        )
    return (
        "<h2>Raw data (level0)</h2><div class='table'><table><tr>"
        "<th>camera</th><th title='txt / video / jpg'>files</th>"
        "<th>video size</th><th>frames</th><th>frames/h</th>"
        "<th title='periods without files'>gaps</th>"
        "<th title='acquisition events from metaEvents'>events</th>"
        f"<th>assessment</th><th></th></tr>{''.join(trs)}</table></div>"
        "<p class='muted'>Without particles the cameras record only a "
        "keep-alive frame every 10 s (360 frames/h).</p>"
    )


async def dayView(request):
    name = request.match_info["dep"]
    day = request.match_info["day"]
    if not DAY_RE.match(day):
        raise web.HTTPNotFound()
    config = request.app[DEPLOYMENTS].config(name)
    rows, fileLists, quicklooks, l0 = await asyncio.get_running_loop().run_in_executor(
        None, _dayData, config, day, request.app[STORE], name
    )
    from . import process

    qlButton = process.dayButtons(name, day, config)
    qn = quote(name)
    l0Hints = {r["camera"]: r["hint"] for r in l0 if r["hint"]}
    trs = []
    for r in rows:
        reason = esc(r["reason"])
        if r["level"] == "level1detect" and r["camera"] in l0Hints:
            reason += f"<div class='muted'>raw data: {esc(l0Hints[r['camera']])}</div>"
        broken = r["state"] == "broken"
        only = process.reprocessLink(name, day, r["level"], retryBroken=broken)
        withKids = process.reprocessLink(name, day, r["level"], True, broken)
        fl = fileLists.get((r["level"], r["camera"]), [])
        details = ""
        if fl:
            details = (
                f"<details><summary>{len(fl)} file(s)</summary><pre>"
                + esc("\n".join(fl))
                + "</pre></details>"
            )
        trs.append(
            f"<tr><td><b>{esc(r['level'])}</b></td><td>{esc(r['camera'])}</td>"
            f"<td>{badge(r['state'])}</td><td>{r['nReal']}</td>"
            f"<td>{r['nNoData']}</td><td>{r['nBroken']}</td>"
            f"<td>{r['nMissing']}</td><td class='muted'>{fmtTime(r['newest'])}</td>"
            f"<td>{reason}{details}</td>"
            f"<td style='white-space:nowrap'>"
            f"<a class='btn small' href='{esc(only)}' "
            f"title='reprocess only this level'>Reprocess</a> "
            f"<a class='btn small' href='{esc(withKids)}' "
            f"title='reprocess this level and all levels that depend on it, "
            f"one after the other'>+ children</a></td></tr>"
        )
    groups = {}  # level -> cards, in the (product) order of quicklooks
    for level, camera, path in quicklooks:
        url = f"/d/{qn}/ql/{day}/{quote(level)}/{camera}"
        title = (
            f"<div class='card-title' id='ql-{esc(level)}-{camera}'>{esc(level)} "
            f"<span class='muted'>{camera}</span></div>"
        )
        if path.endswith(".html"):
            card = f"{title}<a class='btn small' href='{url}'>Open animation</a>"
        else:
            card = (
                f"{title}<a href='{url}'>"
                f"<img class='ql' loading='lazy' src='{url}'></a>"
            )
        groups.setdefault(level, []).append(f"<div class='card'>{card}</div>")
    qls = "".join(
        f"<h3>{esc(level)}</h3><div class='cards' style='grid-template-columns:"
        f"repeat(auto-fill,minmax(420px,1fr))'>{''.join(cards)}</div>"
        for level, cards in groups.items()
    )
    l0Snapshots = {c for lv, c, _ in quicklooks if lv == "level0"}
    d = datetime.datetime.strptime(day, "%Y%m%d")
    prev = (d - datetime.timedelta(days=1)).strftime("%Y%m%d")
    nxt = (d + datetime.timedelta(days=1)).strftime("%Y%m%d")
    body = (
        crumbs(
            ("Overview", "/"),
            (name, f"/d/{qn}#m{day[:6]}"),
            (f"{d:%B %Y}", f"/d/{qn}#m{day[:6]}"),
        )
        + f"<h1>{d:%A, %d %B %Y}</h1>"
        f"<div class='row' style='margin-bottom:14px'>"
        f"<a class='btn small' href='{prev}'>&larr; {prev}</a>"
        f"<a class='btn small' href='{nxt}'>{nxt} &rarr;</a>{qlButton}</div>"
        + level0Table(l0, l0Snapshots)
        + "<h2>Products</h2>"
        f"<div class='table'><table><tr><th>level</th><th>camera</th>"
        f"<th>state</th><th>files</th><th>nodata</th><th>broken</th>"
        f"<th>missing</th><th>newest</th><th>details</th><th></th></tr>"
        f"{''.join(trs)}</table></div><h2>Quicklooks</h2>"
        + (qls if qls else "<p class='muted'>No quicklooks for this day.</p>")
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
    sink = log.add(
        lambda m: messages.append(f"{m.record['level'].name}: {m.record['message']}"),
        level="WARNING",
    )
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
    res = badge("complete", "valid") if ok else badge("broken", "invalid")
    if messages:
        res += "<pre class='wrap'>" + esc("\n".join(messages)) + "</pre>"
    ki = status.knownIssuesFile(tools.DictNoDefault({"filename": path}))
    kiText = "<p class='muted'>No known issues yet.</p>"
    if ki and os.path.isfile(ki):
        with open(ki) as f:
            kiText = f"<pre>{esc(f.read())}</pre>"
    qn = quote(name)
    body = (
        crumbs(("Overview", "/"), (name, f"/d/{qn}"), ("Settings", None))
        + "<h1>Settings</h1>"
        + notice(request.query.get("msg"))
        + f"<div class='panel'><div class='row'><h2 style='margin:0'>{esc(name)}.yaml"
        f"</h2>{res}<span style='flex:1'></span><a class='btn small primary' "
        f"href='/d/{qn}/config/settings'>Edit</a></div>"
        f"<p class='muted'>{esc(path)}</p><pre>{esc(text)}</pre></div>"
        f"<div class='panel'><div class='row'><h2 style='margin:0'>Known issues</h2>"
        f"<span style='flex:1'></span><a class='btn small' "
        f"href='/d/{qn}/config/knownIssues'>Edit</a></div>"
        f"<p class='muted'>{esc(ki)}</p>{kiText}</div>"
    )
    return page(request, f"{name} settings", body)


async def jobList(request):
    jl = request.app[JOBS].list()
    trs = "".join(
        f"<tr><td>{jobBadge(j['state'])}</td>"
        f"<td><a href='/jobs/{j['id']}'>{esc(j['name'])}</a></td>"
        f"<td class='muted'>{esc(j.get('kind') or '')}</td>"
        f"<td class='muted'>{esc(j['executor'])}</td>"
        f"<td class='muted'>{esc(j['created'].replace('T', ' '))}</td></tr>"
        for j in jl
    )
    body = "<h1>Jobs</h1>" + (
        "<div class='table'><table><tr><th>state</th><th>job</th><th>kind</th>"
        f"<th>runs on</th><th>started</th></tr>{trs}</table></div>"
        if jl
        else "<div class='panel muted'>No jobs yet.</div>"
    )
    return page(request, "Jobs", body)


async def jobView(request):
    jm = request.app[JOBS]
    try:
        job = jm.get(request.match_info["id"])
    except (KeyError, FileNotFoundError):
        raise web.HTTPNotFound()
    final = job["state"] in jobs.FINAL
    buttons = []
    if job.get("link") and job["state"] == "done":
        buttons.append(
            f"<a class='btn primary' href='{esc(job['link'])}'>Show result</a>"
        )
    if job.get("deployment"):
        buttons.append(
            f"<a class='btn' href='/d/{quote(job['deployment'])}'>"
            f"{esc(job['deployment'])}</a>"
        )
    if not final:
        warn = " This runs scancel." if job["executor"] == "slurm" else ""
        buttons.append(
            f"<form class='inline' method='post' action='/jobs/{job['id']}/cancel' "
            f"onsubmit=\"return confirm('Stop this job?{warn}')\">"
            f"<button class='danger'>Stop</button></form>"
        )
    body = (
        crumbs(("Jobs", "/jobs"), (job["id"], None)) + f"<h1>{esc(job['name'])}</h1>"
        f"<div class='panel'><dl class='kv'>"
        f"<dt>State</dt><dd>{jobBadge(job['state'])}"
        f"{' <span class=muted>(updates every 5 s)</span>' if not final else ''}</dd>"
        f"<dt>Runs on</dt><dd>{esc(job['executor'])} "
        f"<span class='muted'>({esc(job['handle'])})</span></dd>"
        f"<dt>Started</dt><dd>{esc(job['created'].replace('T', ' '))}</dd>"
        f"<dt>Command</dt><dd><code>{esc(' '.join(job['argv']))}</code></dd></dl>"
        f"<div class='row' style='margin-top:12px'>{''.join(buttons)}</div></div>"
        f"<h2>Log</h2><pre class='log' id='log'>{esc(jm.tail(job['id']))}</pre>"
        "<script>const l=document.getElementById('log');l.scrollTop=l.scrollHeight;"
        "</script>"
    )
    if not final:
        body += "<script>setTimeout(()=>location.reload(),5000)</script>"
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
        "<div class='card' style='max-width:360px;margin:12vh auto'>"
        "<div class='card-title' style='margin-bottom:12px'>Log in</div>"
        + (f"<p class='err'>{esc(error)}</p>" if error else "")
        + "<form method='post' action='/login' class='stack'><input type='password' "
        "name='password' placeholder='Password' autofocus style='width:100%'>"
        "<button class='primary' style='width:100%;justify-content:center'>Log in"
        "</button></form></div>"
    )
    return page(request, "Log in", body)


async def login(request):
    ui = request.app[UI]
    data = await request.post()
    throttle = request.app[THROTTLE]
    addr = request.remote or ""
    if throttle.blocked(addr):
        return await loginForm(request, "too many failed logins, try again later")
    if not auth.checkPassword(ui["stateDir"], data.get("password", "")):
        throttle.fail(addr)
        log.warning(f"UI: failed login from {addr}")
        return await loginForm(request, "wrong password")
    throttle.reset(addr)
    resp = web.HTTPSeeOther("/")
    resp.set_cookie(
        auth.COOKIE,
        auth.makeToken(ui["stateDir"]),
        max_age=auth.MAX_AGE,
        httponly=True,
        secure=request.secure,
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
    os.makedirs(os.path.dirname(uiSettings["statusDb"]), exist_ok=True)
    app[STORE] = status.StatusStore(uiSettings["statusDb"])
    app[JOBS] = jobs.JobManager(uiSettings)
    app[THROTTLE] = auth.LoginThrottle()
    app.add_routes(
        [
            web.get("/", overview),
            web.get("/d/{dep}", calendarView),
            web.post("/d/{dep}/refresh", refresh),
            web.post("/d/{dep}/hide", setHidden),
            web.post("/d/{dep}/show", setHidden),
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
    if getattr(args, "acquisition", None):
        from .. import commissioning

        fname, _ = commissioning.settingsFromAcquisition(args.acquisition)
        extra[os.path.splitext(os.path.basename(fname))[0]] = fname
        log.info(f"settings from the acquisition config: {fname}")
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
    sslContext = None
    if ui["sslCert"]:
        import ssl

        sslContext = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
        sslContext.minimum_version = ssl.TLSVersion.TLSv1_2
        sslContext.load_cert_chain(ui["sslCert"], ui["sslKey"])
    if ui["host"] not in ["127.0.0.1", "localhost", "::1"]:
        if not ui["auth"]:
            log.warning(
                f"UI listens on {ui['host']} without login; set auth: true in the "
                "UI settings"
            )
        if sslContext is None:
            log.warning(
                f"UI listens on {ui['host']} without HTTPS; password and session "
                "cookie are sent unencrypted. Set sslCert and sslKey"
            )
    app = createApp(ui, extra)
    web.run_app(app, host=ui["host"], port=int(ui["port"]), ssl_context=sslContext)
