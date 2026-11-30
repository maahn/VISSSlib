"""
Edit a deployment's settings file and its knownIssues file.

Changes are validated before they are saved, shown as a diff, written
atomically (no backup copies) and committed when the file is in a git
repository. A save is refused if the file changed since it was opened.
"""

import asyncio
import difflib
import hashlib
import os
import subprocess
from urllib.parse import quote

from aiohttp import web

from .. import status, tools
from . import app as uiApp

MAX_SIZE = 1_000_000


def _files(request, name):
    path = request.app[uiApp.DEPLOYMENTS].path(name)
    return {
        "settings": path,
        "knownIssues": status.knownIssuesFile(tools.DictNoDefault({"filename": path})),
    }


def _read(path):
    if not os.path.isfile(path):
        return ""
    with open(path) as f:
        return f.read()


def _hash(text):
    return hashlib.sha256(text.encode()).hexdigest()


def validate(which, path, text):
    """
    Check new file content.

    Returns
    -------
    (bool, list of str)
        Whether it is valid, and messages (errors and warnings).
    """
    import yaml

    try:
        content = yaml.safe_load(text)
    except yaml.YAMLError as e:
        return False, [f"ERROR: not valid YAML: {e}"]
    if which == "knownIssues":
        try:
            status.parseKnownIssues(content)
        except (ValueError, TypeError) as e:
            return False, [f"ERROR: {e}"]
        return True, []
    if not isinstance(content, dict):
        return False, ["ERROR: settings must be a mapping"]
    # read the new content with readSettings from the same directory, so that
    # relative paths resolve the same way
    tmp = os.path.join(
        os.path.dirname(path), f".{os.path.basename(path)}.{os.getpid()}.check.yaml"
    )
    try:
        with open(tmp, "w") as f:
            f.write(text)
        return uiApp._validate(tmp)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _gitRoot(path):
    res = subprocess.run(
        ["git", "-C", os.path.dirname(path), "rev-parse", "--show-toplevel"],
        capture_output=True,
        text=True,
    )
    return res.stdout.strip() if res.returncode == 0 else None


def save(path, text, message):
    """
    Write the file atomically and commit it if it is in a git repository.

    Returns
    -------
    str
        What was done.
    """
    mode = os.stat(path).st_mode & 0o777 if os.path.exists(path) else 0o664
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        f.write(text)
    os.chmod(tmp, mode)
    os.replace(tmp, path)
    root = _gitRoot(path)
    if root is None:
        return "saved (not in a git repository)"
    rel = os.path.relpath(path, root)
    subprocess.run(["git", "-C", root, "add", "--", rel], check=True)
    res = subprocess.run(
        ["git", "-C", root, "commit", "-m", message, "--", rel],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        return f"saved, but git commit failed: {res.stdout}{res.stderr}".strip()
    return f"saved and committed in {root}"


def _editPage(request, name, which, text, base, messages=None, diff=None, ok=None):
    esc = uiApp.esc
    path = _files(request, name)[which]
    parts = [
        f"<h1><a href='/d/{quote(name)}/config'>{esc(name)}</a> edit {which}</h1>",
        f"<p class='muted'>{esc(path)}</p>",
    ]
    if messages:
        parts.append(f"<pre>{esc(chr(10).join(messages))}</pre>")
    if diff is not None:
        parts.append(
            "<h2>Changes</h2><pre>" + (esc(diff) if diff else "no changes") + "</pre>"
        )
    canSave = ok and diff
    parts.append(
        f"<form method='post' action='/d/{quote(name)}/config/{which}'>"
        f"<input type='hidden' name='base' value='{esc(base)}'>"
        f"<textarea name='text' rows='30' style='width:100%;font-family:monospace'>"
        f"{esc(text)}</textarea>"
        f"<p><button name='action' value='check'>Check and show changes</button> "
        + (
            "<input name='message' size='50' placeholder='commit message' "
            "required> <button name='action' value='save'>Save</button>"
            if canSave
            else ""
        )
        + "</p></form>"
    )
    return uiApp.page(request, f"{name} edit", "".join(parts))


def _which(request):
    which = request.match_info["which"]
    if which not in ["settings", "knownIssues"]:
        raise web.HTTPNotFound()
    return which


async def editForm(request):
    name = request.match_info["dep"]
    which = _which(request)
    text = _read(_files(request, name)[which])
    return _editPage(request, name, which, text, _hash(text))


async def editSubmit(request):
    name = request.match_info["dep"]
    which = _which(request)
    path = _files(request, name)[which]
    data = await request.post()
    text = data.get("text", "").replace("\r\n", "\n")
    if len(text) > MAX_SIZE:
        raise web.HTTPRequestEntityTooLarge(MAX_SIZE, len(text))
    if text and not text.endswith("\n"):
        text += "\n"
    base = data.get("base", "")
    current = _read(path)
    if _hash(current) != base:
        return _editPage(
            request,
            name,
            which,
            text,
            base,
            messages=[
                "ERROR: the file changed since you opened it. Copy your changes, "
                "reload the editor and apply them again."
            ],
        )
    ok, messages = await asyncio.get_running_loop().run_in_executor(
        None, validate, which, path, text
    )
    diff = "".join(
        difflib.unified_diff(
            current.splitlines(True),
            text.splitlines(True),
            fromfile=f"{os.path.basename(path)} (saved)",
            tofile=f"{os.path.basename(path)} (new)",
        )
    )
    if data.get("action") == "save" and ok and diff:
        message = data.get("message", "").strip() or f"Update {os.path.basename(path)}"
        result = await asyncio.get_running_loop().run_in_executor(
            None, save, path, text, f"{message}\n\n(edited in the VISSS UI)"
        )
        raise web.HTTPSeeOther(f"/d/{quote(name)}/config?msg={quote(result)}")
    if not ok:
        messages = ["Not saved: the content is not valid."] + messages
    return _editPage(request, name, which, text, base, messages, diff, ok)


def routes():
    return [
        web.get("/d/{dep}/config/{which}", editForm),
        web.post("/d/{dep}/config/{which}", editSubmit),
    ]
