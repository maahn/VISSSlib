"""
Layers of the VISSSlib settings.

A deployment's settings are merged from, lowest precedence first:

1. ``tools.DEFAULT_SETTINGS``: defaults of the code,
2. the generation profile ``instruments/generations/<visssGen>.yaml``: values
   that depend on the VISSS generation (e.g. coefficients derived for its
   resolution),
3. the instrument ``instruments/<instrument>.yaml`` (only if the deployment sets
   ``instrument``): cameras, calibration and other settings of one physical
   VISSS, per period of its hardware,
4. the files listed in the deployment's ``include`` (e.g. rotation priors or
   site specific secrets kept elsewhere),
5. the deployment's settings file itself.

All layers hold ordinary settings keys. ``dataFixes`` is the union of all
layers, every other key is replaced by the higher layer. Strings may refer to
environment variables as ``${NAME}``.
"""

from __future__ import annotations

import datetime
import os
import re
from collections.abc import Callable, Iterable
from typing import Any

import flatten_dict
import yaml
from loguru import logger as log

#: directory with the instrument files and the generation profiles
INSTRUMENTS_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "instruments"
)

#: data fixes that used to be implemented as tests of the site name in the
#: code. They are added to the settings of these sites so that existing
#: deployment files keep working; list them in the deployment file instead.
LEGACY_SITE_DATAFIXES: dict[str, list[str]] = {
    "mosaic": ["captureTimeUnreliable", "noStatusFiles"],
    "lim": ["asciiFormat03Early"],
}

#: old names of settings and their new names
LEGACY_KEYS = {
    "mosaicFrameMappingExclude": "frameMappingExclude",
    "mosaicFrameMappingFallback": "frameMappingFallback",
    "mosaicFallbackFixes": "frameMappingFallbackFixes",
}
#: old names of data fixes and their new names
LEGACY_DATAFIXES = {"mosaicFrameMapping": "frameMapping"}

DATAFIXES = ("dataFixes",)

Flat = dict[tuple[str, ...], Any]


class SettingsError(ValueError):
    """Inconsistent settings layers."""


def loadFlat(fname: str) -> Flat:
    """Read a YAML file and flatten it (keys are tuples of the nested keys)."""
    with open(fname) as stream:
        content = yaml.load(stream, Loader=yaml.Loader)
    if content is None:
        return {}
    if not isinstance(content, dict):
        raise SettingsError(f"{fname} does not hold a mapping")
    return normalize(flatten_dict.flatten(content))


def normalize(flat: Flat) -> Flat:
    """Rename legacy keys and data fixes (with a warning)."""
    for old, new in LEGACY_KEYS.items():
        if (old,) in flat:
            log.warning(f"setting {old} is now called {new}")
            flat[(new,)] = flat.pop((old,))
    fixes = flat.get(DATAFIXES)
    if fixes:
        for old, new in LEGACY_DATAFIXES.items():
            if old in fixes:
                log.warning(f"dataFix {old} is now called {new}")
                flat[DATAFIXES] = [new if f == old else f for f in fixes]
    return flat


def warnUnknownKeys(
    flat: Flat, defaultKeys: Iterable[tuple[str, ...]], source: str
) -> None:
    """Warn about keys that are not in the default settings."""
    known = set(defaultKeys)
    for key in flat:
        if key in known:
            continue
        # free form: rotation priors and the dates of the radar offsets
        if key[0] == "rotate" or key[:3] == ("aux", "radar", "calibrationOffset"):
            continue
        log.warning(
            f"Key {key} in {source} is not in the default settings and might be unused."
        )


def _toDate(value: Any, what: str) -> datetime.date:
    if isinstance(value, datetime.datetime):
        return value.date()
    if isinstance(value, datetime.date):
        return value
    text = str(value).strip()
    if text == "today":
        return datetime.date.today()
    digits = text.replace("-", "")[:8]
    try:
        return datetime.datetime.strptime(digits, "%Y%m%d").date()
    except ValueError:
        raise SettingsError(f"cannot read {what} {value!r} as a date") from None


def generationFile(visssGen: str) -> str:
    return os.path.join(INSTRUMENTS_DIR, "generations", f"{visssGen}.yaml")


def instrumentFile(instrument: str, dirname: str) -> str:
    """
    File of an instrument: a name of the instruments shipped with VISSSlib, or
    a path (absolute or relative to the deployment's settings file).
    """
    if "/" in instrument or instrument.endswith((".yaml", ".yml")):
        path = os.path.join(dirname, os.path.expanduser(instrument))
    else:
        path = os.path.join(INSTRUMENTS_DIR, f"{instrument}.yaml")
    if not os.path.isfile(path):
        available = sorted(
            f[:-5] for f in os.listdir(INSTRUMENTS_DIR) if f.endswith(".yaml")
        )
        raise SettingsError(
            f"instrument {instrument} not found, available: {available}"
        )
    return path


def instrumentLayer(
    fname: str, start: Any, end: Any
) -> tuple[str, Flat, dict[str, str]]:
    """
    Settings of an instrument for a deployment from start to end.

    Returns
    -------
    generation : str
    settings : dict
        Flattened settings of the period that is valid at start (accumulated
        over all earlier periods).
    cameras : dict
        Serial numbers of leader and follower.
    """
    with open(fname) as stream:
        content = yaml.safe_load(stream) or {}
    generation = content.get("generation")
    periods = content.get("periods") or {}
    if not generation or not periods:
        raise SettingsError(f"{fname} needs generation and periods")
    dates = sorted((_toDate(k, f"period of {fname}"), k) for k in periods)
    startDate = _toDate(start, "start")
    endDate = _toDate(end, "end") if end is not None else startDate
    if startDate < dates[0][0]:
        raise SettingsError(
            f"deployment starts {startDate} before the first period of {fname}"
        )
    settings: Flat = {}
    cameras: dict[str, str] = {}
    for date, key in dates:
        period = periods[key] or {}
        if date > startDate:
            if date <= endDate:
                raise SettingsError(
                    f"the hardware of {os.path.basename(fname)} changes on {date}, "
                    f"within the deployment ({startDate} - {endDate}): split the "
                    "deployment at that date"
                )
            break
        if period.get("cameras"):
            cameras = {k: str(v) for k, v in period["cameras"].items()}
        if period.get("settings"):
            settings.update(normalize(flatten_dict.flatten(period["settings"])))
    return generation, settings, cameras


def findInstrument(
    leader: str, follower: str, generation: str, date: Any
) -> str | None:
    """
    Name of the instrument shipped with VISSSlib that had the cameras leader and
    follower (serial numbers, optionally with role prefix) at date, or None.
    """
    serials = (leader.split("_")[-1], follower.split("_")[-1])
    for f in sorted(os.listdir(INSTRUMENTS_DIR)):
        if not f.endswith(".yaml"):
            continue
        path = os.path.join(INSTRUMENTS_DIR, f)
        try:
            gen, _, cameras = instrumentLayer(path, date, date)
        except SettingsError:
            continue
        if (
            gen == generation
            and (cameras.get("leader"), cameras.get("follower")) == serials
        ):
            return f[:-5]
    return None


def checkCameras(
    config: Flat, cameras: dict[str, str], deploymentKeys: Iterable
) -> None:
    """
    Fill in leader/follower from the instrument's serial numbers, or check that
    the deployment's leader/follower (e.g. ``trigger_S1145792``) have them.
    """
    deploymentKeys = set(deploymentKeys)
    for role in ("leader", "follower"):
        serial = cameras.get(role)
        if serial is None:
            continue
        if (role,) not in deploymentKeys:
            config[(role,)] = f"{role}_{serial}"
            continue
        name = config.get((role,))
        if name is not None and str(name).split("_")[-1] != serial:
            raise SettingsError(
                f"{role} {name} of the deployment is not camera {serial} of the instrument"
            )


_ENVVAR = re.compile(r"\$\{(\w+)\}")


def expandEnv(value: Any, environ: Callable[[str], str | None] = os.environ.get) -> Any:
    """Replace ``${NAME}`` in strings by environment variables."""
    if not isinstance(value, str) or "${" not in value:
        return value

    def repl(m: re.Match) -> str:
        v = environ(m.group(1))
        if v is None:
            raise SettingsError(f"environment variable {m.group(1)} is not set")
        return v

    return _ENVVAR.sub(repl, value)


def mergeLayers(
    fname: str, default: dict, extraDataFixes: Iterable[str] = ()
) -> tuple[Flat, list[str]]:
    """
    Merge the layers of the settings file fname.

    Parameters
    ----------
    fname : str
        Deployment settings file.
    default : dict
        Nested default settings.
    extraDataFixes : iterable of str
        Data fixes that apply to every deployment.

    Returns
    -------
    settings : dict
        Flattened merged settings.
    sources : list of str
        Files that were merged, lowest precedence first.
    """
    defaultFlat = flatten_dict.flatten(default)
    dirname = os.path.dirname(os.path.abspath(fname))

    deployment = loadFlat(fname)
    warnUnknownKeys(deployment, defaultFlat, os.path.basename(fname))

    includes = deployment.get(("include",)) or []
    if isinstance(includes, str):
        includes = [includes]
    included: list[tuple[str, Flat]] = []
    for inc in includes:
        path = os.path.join(dirname, os.path.expanduser(expandEnv(inc)))
        layer = loadFlat(path)
        if ("include",) in layer or ("instrument",) in layer:
            raise SettingsError(
                f"{path}: include and instrument only in the deployment file"
            )
        warnUnknownKeys(layer, defaultFlat, path)
        included.append((path, layer))

    def lookup(key: tuple[str, ...]) -> Any:
        value = deployment.get(key)
        for _, layer in included:
            if value is None:
                value = layer.get(key)
        return value

    layers: list[tuple[str, Flat]] = []
    visssGen = lookup(("visssGen",))
    instrument = lookup(("instrument",))
    cameras: dict[str, str] = {}
    if instrument:
        instFile = instrumentFile(instrument, dirname)
        start = lookup(("start",))
        if start is None:
            raise SettingsError("a deployment with an instrument needs a start date")
        generation, instSettings, cameras = instrumentLayer(
            instFile, start, lookup(("end",))
        )
        warnUnknownKeys(instSettings, defaultFlat, instFile)
        if visssGen is not None and visssGen != generation:
            raise SettingsError(
                f"visssGen {visssGen} of the deployment differs from the generation "
                f"{generation} of instrument {instrument}"
            )
        visssGen = generation
        instSettings[("visssGen",)] = generation
        layers.append((instFile, instSettings))
    if visssGen:
        genFile = generationFile(visssGen)
        if os.path.isfile(genFile):
            genSettings = loadFlat(genFile)
            warnUnknownKeys(genSettings, defaultFlat, genFile)
            layers.insert(0, (genFile, genSettings))
        else:
            log.warning(f"no generation profile for VISSS generation {visssGen}")
    layers += included
    layers.append((fname, deployment))

    config: Flat = dict(defaultFlat)
    fixes = list(extraDataFixes)
    for _, layer in layers:
        for fix in layer.get(DATAFIXES) or []:
            if fix not in fixes:
                fixes.append(fix)
        config.update({k: v for k, v in layer.items() if k != DATAFIXES})
    for fix in LEGACY_SITE_DATAFIXES.get(str(config.get(("site",))), []):
        if fix not in fixes:
            fixes.append(fix)
    config[DATAFIXES] = fixes

    deploymentKeys = set(deployment)
    for _, layer in included:
        deploymentKeys |= set(layer)
    checkCameras(config, cameras, deploymentKeys)

    for key, value in config.items():
        if isinstance(value, list):
            config[key] = [expandEnv(v) for v in value]
        else:
            config[key] = expandEnv(value)

    return config, [src for src, _ in layers]


def redundantKeys(fname: str, default: dict) -> list[tuple[tuple[str, ...], Any]]:
    """
    Keys of a deployment file that only repeat the value of its instrument or
    generation profile and can be removed from the file.
    """
    defaultFlat = flatten_dict.flatten(default)
    deployment = loadFlat(fname)
    if not deployment.get(("instrument",)):
        return []
    dirname = os.path.dirname(os.path.abspath(fname))
    generation, instSettings, cameras = instrumentLayer(
        instrumentFile(deployment[("instrument",)], dirname),
        deployment.get(("start",)),
        deployment.get(("end",)),
    )
    below = dict(defaultFlat)
    genFile = generationFile(generation)
    if os.path.isfile(genFile):
        below.update(loadFlat(genFile))
    below.update(instSettings)
    below[("visssGen",)] = generation
    for role in ("leader", "follower"):
        if role in cameras:
            below[(role,)] = f"{role}_{cameras[role]}"
    return [
        (k, v)
        for k, v in deployment.items()
        if k != DATAFIXES and k in below and below[k] == v
    ]
