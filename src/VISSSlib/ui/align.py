"""Camera alignment pages: pick a leader and a follower file, run, show moves."""

import datetime
import os
import re
import time
from urllib.parse import quote

from aiohttp import web

from .. import commissioning, files
from . import app as uiApp

TIME_RE = re.compile(r"^[0-9]{8}-[0-9]{6}$")


def _level0Files(config, day, camera):
    """(start time, path, mtime) of the level0 txt files of a camera and day."""
    out = []
    for f in sorted(files.FindFiles(day, camera, config).listFiles("level0txt")):
        m = re.search(r"([0-9]{8}-[0-9]{6})", os.path.basename(f))
        if m:
            out.append((m.group(1), f, os.path.getmtime(f)))
    return out


def _defaultDay(config):
    if str(config.end) == "today":
        return datetime.date.today().strftime("%Y%m%d")
    return uiApp._toDate(config.end).strftime("%Y%m%d")


def _closest(times, target):
    if not times:
        return None
    t0 = datetime.datetime.strptime(target, "%Y%m%d-%H%M%S")
    return min(
        times,
        key=lambda t: abs(datetime.datetime.strptime(t, "%Y%m%d-%H%M%S") - t0),
    )


def _readReport(config, leaderTime):
    import yaml

    fname = os.path.join(
        commissioning.alignmentDir(config, leaderTime),
        f"alignment_{leaderTime}.yaml",
    )
    if not os.path.isfile(fname):
        return None
    with open(fname) as f:
        return yaml.safe_load(f)


def _previousRuns(config, n=20):
    base = commissioning.alignmentDir(config)
    if not os.path.isdir(base):
        return []
    runs = []
    for d in sorted(os.listdir(base), reverse=True):
        if TIME_RE.match(d):
            rep = _readReport(config, d)
            if rep is not None:
                runs.append((d, rep))
        if len(runs) >= n:
            break
    return runs


def _options(entries, selected, newFileInt):
    now = time.time()
    opts = []
    for t, _, mtime in entries:
        note = ""
        if now - mtime < newFileInt:
            note = " (may still be recording)"
        sel = " selected" if t == selected else ""
        opts.append(
            f"<option value='{t}'{sel}>{t[9:11]}:{t[11:13]}:{t[13:15]}{note}</option>"
        )
    return "".join(opts)


async def alignForm(request):
    name = request.match_info["dep"]
    config = request.app[uiApp.DEPLOYMENTS].config(name)
    day = request.query.get("day") or _defaultDay(config)
    if not uiApp.DAY_RE.match(day):
        raise web.HTTPBadRequest(text="day must be YYYYMMDD")
    leader = _level0Files(config, day, "leader")
    follower = _level0Files(config, day, "follower")
    newFileInt = float(config.newFileInt)

    # default: the newest leader file that is complete, the closest follower
    lTimes = [t for t, _, m in leader if time.time() - m >= newFileInt]
    lDefault = (lTimes or [t for t, _, _ in leader] or [None])[-1]
    fDefault = _closest([t for t, _, _ in follower], lDefault) if lDefault else None

    esc = uiApp.esc
    if leader and follower:
        form = (
            f"<form method='post' action='/d/{quote(name)}/align'>"
            f"<table><tr><td>Leader file</td><td><select name='leader'>"
            f"{_options(leader, lDefault, newFileInt)}</select></td></tr>"
            f"<tr><td>Follower file</td><td><select name='follower'>"
            f"{_options(follower, fDefault, newFileInt)}</select></td></tr>"
            f"<tr><td>min. matched particles</td><td><input name='minSamples4rot' "
            f"size='5' placeholder='90'> <span class='muted'>lower for files with "
            f"few particles</span></td></tr></table>"
            f"<p><button>Check alignment</button></p></form>"
            f"<p class='muted'>Runs level1detect for both files, estimates the "
            f"rotation and matches the particles (a few minutes). The files must "
            f"overlap in time and be complete.</p>"
        )
    else:
        form = (
            f"<p class='err'>No level0 files of "
            f"{'leader' if not leader else 'follower'} on {esc(day)}.</p>"
        )

    runs = []
    for lt, rep in _previousRuns(config):
        first = rep.get("moves", [""])[0] if rep.get("moves") else ""
        runs.append(
            f"<tr><td><a href='/d/{quote(name)}/align/{lt}'>{lt}</a></td>"
            f"<td>{esc(rep.get('followerTime'))}</td><td>{esc(first)}</td></tr>"
        )
    active = request.app[uiApp.JOBS].active(deployment=name, kind="align")
    activeHtml = "".join(
        f"<p>Running: <a href='/jobs/{j['id']}'>{esc(j['name'])}</a></p>"
        for j in active
    )
    body = (
        f"<h1><a href='/d/{quote(name)}'>{esc(name)}</a> camera alignment</h1>"
        f"<form method='get'>Day <input name='day' value='{esc(day)}' size='9'> "
        f"<button>Show files</button></form>{activeHtml}{form}"
        f"<h2>Previous checks</h2>"
        + (
            "<table><tr><th>leader file</th><th>follower file</th><th>first move"
            f"</th></tr>{''.join(runs)}</table>"
            if runs
            else "<p class='muted'>none</p>"
        )
    )
    return uiApp.page(request, f"{name} alignment", body)


async def alignSubmit(request):
    name = request.match_info["dep"]
    deps = request.app[uiApp.DEPLOYMENTS]
    config = deps.config(name)
    data = await request.post()
    lt, ft = data.get("leader", ""), data.get("follower", "")
    try:
        for t in [lt, ft]:
            assert TIME_RE.match(t)
            datetime.datetime.strptime(t, "%Y%m%d-%H%M%S")
    except (AssertionError, ValueError):
        raise web.HTTPBadRequest(text="times must be YYYYMMDD-HHMMSS")
    for camera, t in [("leader", lt), ("follower", ft)]:
        try:
            commissioning.findLevel0File(t, camera, config)
        except FileNotFoundError:
            raise web.HTTPBadRequest(text=f"no {camera} file at {t}")
    minSamples = data.get("minSamples4rot", "").strip()
    if minSamples and not minSamples.isdigit():
        raise web.HTTPBadRequest(text="min. matched particles must be a number")
    ui = request.app[uiApp.UI]
    argv = [
        ui["python"],
        "-m",
        "VISSSlib",
        "commissioning.alignCameras",
        deps.path(name),
        lt,
        ft,
        "--skip-existing",
    ]
    if minSamples:
        argv += ["--min-samples4rot", minSamples]
    job = request.app[uiApp.JOBS].submit(
        f"alignment {name} {lt} / {ft}",
        argv,
        deployment=name,
        kind="align",
        link=f"/d/{quote(name)}/align/{lt}",
    )
    raise web.HTTPSeeOther(f"/jobs/{job['id']}")


async def alignResult(request):
    import yaml

    name = request.match_info["dep"]
    lt = request.match_info["lt"]
    if not TIME_RE.match(lt):
        raise web.HTTPNotFound()
    config = request.app[uiApp.DEPLOYMENTS].config(name)
    rep = _readReport(config, lt)
    esc = uiApp.esc
    if rep is None:
        raise web.HTTPNotFound(text="no alignment result for this file")

    def cls(m):
        return "err" if ("NO CLEAR PEAK" in m or "no peak" in m) else ""

    moves = "".join(f"<li class='{cls(m)}'>{esc(m)}</li>" for m in rep["moves"])
    rows = []
    for key, label in [
        ("leaderSharpPlane", "leader sharp plane (y)"),
        ("followerSharpPlane", "follower sharp plane (x)"),
    ]:
        r = rep[key]
        rows.append(
            f"<tr><td>{label}</td><td>{esc(r['offset'])} px</td>"
            f"<td>{esc(r['offset_mm'])} ± {esc(r['offset_err_mm'])} mm</td>"
            f"<td>{esc(r['contrast'])}</td>"
            f"<td>{'yes' if r['clear'] else 'no'}</td><td>{r['nParticles']}</td></tr>"
        )
    v, rot = rep["vertical"], rep["rotation"]
    body = (
        f"<h1><a href='/d/{quote(name)}/align'>{esc(name)}</a> alignment "
        f"{esc(lt)}</h1>"
        f"<p class='muted'>leader file {esc(lt)}, follower file "
        f"{esc(rep['followerTime'])}</p>"
        f"<h2>Moves</h2><ol>{moves}</ol>"
        f"<p class='muted'>Sideways moves: positive = toward the other camera's "
        f"side. Check the signs once with a known move.</p>"
        f"<table><tr><th></th><th>offset</th><th></th><th>contrast</th>"
        f"<th>clear</th><th>particles</th></tr>{''.join(rows)}</table>"
        f"<p>Ofz {esc(v['Ofz'])} px = {esc(v['Ofz_mm'])} mm, vertical overlap "
        f"{v['overlap']:.0%}; roll {esc(rot['roll_deg'])}°, pitch "
        f"{esc(rot['pitch_deg'])}°</p>"
        f"<img class='ql' src='/d/{quote(name)}/align/{lt}/plot'>"
        f"<p><a href='/d/{quote(name)}/align?day={_today(config)}'>"
        f"<button>Re-check after moving</button></a></p>"
        f"<h2>Rotation for the settings file</h2>"
        f"<pre>{esc(yaml.safe_dump({'rotate': rep['rotate']}))}</pre>"
    )
    return uiApp.page(request, f"{name} alignment", body)


def _today(config):
    return _defaultDay(config)


async def alignPlot(request):
    name = request.match_info["dep"]
    lt = request.match_info["lt"]
    if not TIME_RE.match(lt):
        raise web.HTTPNotFound()
    config = request.app[uiApp.DEPLOYMENTS].config(name)
    path = os.path.join(commissioning.alignmentDir(config, lt), f"alignment_{lt}.png")
    if not os.path.isfile(path):
        raise web.HTTPNotFound()
    return web.FileResponse(path)


def routes():
    return [
        web.get("/d/{dep}/align", alignForm),
        web.post("/d/{dep}/align", alignSubmit),
        web.get("/d/{dep}/align/{lt}", alignResult),
        web.get("/d/{dep}/align/{lt}/plot", alignPlot),
    ]
