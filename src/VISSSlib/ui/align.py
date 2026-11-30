"""Camera alignment pages: pick a leader and a follower file, run, show moves."""

import datetime
import os
import re
import time
from urllib.parse import quote

from aiohttp import web

from .. import commissioning, files
from . import app as uiApp
from . import theme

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
    qn = quote(name)
    if leader and follower:
        form = (
            f"<form method='post' action='/d/{qn}/align' class='panel'>"
            "<h2 style='margin-top:0'>New check</h2><div class='grid'>"
            "<label class='field'><span>Leader file</span><select name='leader'>"
            f"{_options(leader, lDefault, newFileInt)}</select></label>"
            "<label class='field'><span>Follower file</span><select name='follower'>"
            f"{_options(follower, fDefault, newFileInt)}</select></label>"
            "<label class='field'><span>Min. matched particles</span>"
            "<input name='minSamples4rot' placeholder='90' style='width:110px'>"
            "</label></div><p class='muted'>Runs level1detect for both files, "
            "estimates the rotation and matches the particles (a few minutes). The "
            "files must overlap in time and be complete; lower the minimum for "
            "files with few particles.</p>"
            "<button class='primary'>Check alignment</button></form>"
        )
    else:
        form = (
            "<div class='notice err'>No level0 files of "
            f"{'leader' if not leader else 'follower'} on {esc(day)}.</div>"
        )

    runs = []
    for lt, rep in _previousRuns(config):
        first = rep.get("moves", [""])[0] if rep.get("moves") else ""
        runs.append(
            f"<tr><td><a href='/d/{qn}/align/{lt}'><b>{lt}</b></a></td>"
            f"<td>{esc(rep.get('followerTime'))}</td>"
            f"<td class='muted'>{esc(first)}</td></tr>"
        )
    active = request.app[uiApp.JOBS].active(deployment=name, kind="align")
    activeHtml = "".join(
        f"<div class='notice'>Running: <a href='/jobs/{j['id']}'>"
        f"{esc(j['name'])}</a></div>"
        for j in active
    )
    body = (
        uiApp.crumbs(("Overview", "/"), (name, f"/d/{qn}"), ("Camera alignment", None))
        + "<h1>Camera alignment</h1>"
        "<p class='muted'>Puts the sharp plane of each camera in the middle of the "
        "other camera's field of view and the cameras at the same height.</p>"
        f"<form method='get' class='row' style='margin-bottom:14px'>"
        f"<label class='field'><span>Day</span><input name='day' value='{esc(day)}' "
        "style='width:120px'></label><button style='align-self:flex-end'>Show "
        f"files</button></form>{activeHtml}{form}"
        "<h2>Previous checks</h2>"
        + (
            "<div class='table'><table><tr><th>leader file</th><th>follower file"
            f"</th><th>first move</th></tr>{''.join(runs)}</table></div>"
            if runs
            else "<div class='panel muted'>No checks yet.</div>"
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

    qn = quote(name)
    v, rot = rep["vertical"], rep["rotation"]

    def moveCard(title, r, other, axis):
        off, err = r["offset_mm"], r["offset_err_mm"]
        if off is None:
            return (
                f"<div class='card'><div class='card-title'>{title}</div>"
                f"<p class='err'>No sharp plane found.</p></div>"
            )
        direction = "toward" if off > 0 else "away from"
        state = "complete" if r["clear"] else "broken"
        label = (
            "clear peak"
            if r["clear"]
            else ("peak at the edge" if r["atEdge"] else "no clear peak")
        )
        return (
            f"<div class='card'><div class='card-title'>{title} "
            f"{theme.badge(state, label)}</div>"
            f"<div style='font-size:30px;font-weight:700;margin:8px 0 2px'>"
            f"{abs(off):.1f} <span style='font-size:16px' class='muted'>± "
            f"{f'{err:.1f}' if err is not None else '?'} mm</span></div>"
            f"<div>sideways along {axis}, {direction} the {other}'s side</div>"
            f"<div class='muted' style='font-size:13px;margin-top:6px'>offset "
            f"{r['offset']:+.0f} px · contrast {r['contrast']:.2f} · "
            f"{r['nParticles']} particles</div></div>"
        )

    vdir = "down" if v["Ofz"] < 0 else "up"
    cards = (
        moveCard("Move follower", rep["leaderSharpPlane"], "leader", "y")
        + moveCard("Move leader", rep["followerSharpPlane"], "follower", "x")
        + "<div class='card'><div class='card-title'>Height of follower</div>"
        f"<div style='font-size:30px;font-weight:700;margin:8px 0 2px'>"
        f"{abs(v['Ofz_mm'] or 0):.1f} <span style='font-size:16px' class='muted'>"
        f"mm</span></div><div>move {vdir}</div><div class='muted' "
        f"style='font-size:13px;margin-top:6px'>Ofz {v['Ofz']:+.0f} px · vertical "
        f"overlap {v['overlap']:.0%} · roll {rot['roll_deg']:+.2f}° · pitch "
        f"{rot['pitch_deg']:+.2f}°</div></div>"
    )
    body = (
        uiApp.crumbs(
            ("Overview", "/"),
            (name, f"/d/{qn}"),
            ("Camera alignment", f"/d/{qn}/align"),
            (lt, None),
        )
        + f"<h1>Alignment {esc(lt[:4])}-{esc(lt[4:6])}-{esc(lt[6:8])} "
        f"{esc(lt[9:11])}:{esc(lt[11:13])}</h1>"
        f"<p class='muted'>Leader file {esc(lt)}, follower file "
        f"{esc(rep['followerTime'])}. Check the directions once with a known "
        "move.</p>"
        f"<div class='cards' style='margin-bottom:16px'>{cards}</div>"
        f"<div class='row' style='margin-bottom:16px'><a class='btn primary' "
        f"href='/d/{qn}/align?day={_today(config)}'>Re-check after moving</a></div>"
        f"<div class='panel'><img class='ql' style='margin:0' "
        f"src='/d/{qn}/align/{lt}/plot'></div>"
        "<details><summary>Move instructions as text</summary><ol>"
        + "".join(f"<li>{esc(m)}</li>" for m in rep["moves"])
        + "</ol></details>"
        "<h2>Rotation for the settings file</h2>"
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
