"""Look of the UI: CSS, page frame and small HTML helpers (no external files)."""

import html

#: state -> (background, text) for badges and calendar cells
STATE_COLORS = {
    "complete": ("#22a06b", "#fff"),
    "noinput": ("#c9d1dc", "#29313d"),
    "nodata": ("#a7e3c4", "#0f3d27"),  # pale green: done, nothing to measure
    "waiting": ("#4c9aff", "#fff"),
    "accepted": ("#9f7aea", "#fff"),
    "outdated": ("#f2c94c", "#2b2100"),
    "partial": ("#f2994a", "#2b1400"),
    "missing": ("#eb5757", "#fff"),
    "broken": ("#a4161a", "#fff"),
    None: ("transparent", "#888"),
}

LOGO = (
    "<svg viewBox='0 0 24 24' width='22' height='22' aria-hidden='true'>"
    "<defs><linearGradient id='g' x1='0' y1='0' x2='1' y2='1'>"
    "<stop offset='0' stop-color='#7cc4ff'/><stop offset='1' stop-color='#4f6bff'/>"
    "</linearGradient></defs><g stroke='url(#g)' stroke-width='2' "
    "stroke-linecap='round' fill='none'>"
    "<path d='M12 2v20M3.3 7l17.4 10M3.3 17L20.7 7'/>"
    "<path d='M9.5 3.5L12 6l2.5-2.5M9.5 20.5L12 18l2.5 2.5"
    "M3.6 10.4l3.4-.9-.9-3.4M20.4 13.6l-3.4.9.9 3.4"
    "M3.6 13.6l3.4.9-.9 3.4M20.4 10.4l-3.4-.9.9-3.4'/></g></svg>"
)

CSS = """
:root {
  --bg:#f4f6fa; --surface:#ffffff; --surface2:#eef2f7; --fg:#172033;
  --muted:#5f6b7e; --line:#dfe4ec; --accent:#3b6cf6; --accentSoft:#e7eeff;
  --accentFg:#ffffff; --danger:#d93636; --ok:#22a06b;
  --shadow:0 1px 2px rgba(16,24,40,.05),0 2px 8px rgba(16,24,40,.06);
  --radius:12px; --mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
  color-scheme:light;
}
@media (prefers-color-scheme: dark) { :root {
  --bg:#0d1117; --surface:#151b23; --surface2:#1c242e; --fg:#e6edf3;
  --muted:#8d98a8; --line:#28313c; --accent:#5b8cff; --accentSoft:#1b2a47;
  --accentFg:#ffffff; --danger:#ff6b6b; --ok:#3fcf8e;
  --shadow:0 1px 2px rgba(0,0,0,.4),0 4px 16px rgba(0,0,0,.25);
  color-scheme:dark;
} }
* { box-sizing:border-box; }
html { -webkit-text-size-adjust:100%; }
body { margin:0; font:14px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
  background:var(--bg); color:var(--fg); }
a { color:var(--accent); text-decoration:none; }
a:hover { text-decoration:underline; }
code { font-family:var(--mono); font-size:12.5px; background:var(--surface2);
  padding:1px 5px; border-radius:6px; }

/* top bar */
.top { position:sticky; top:0; z-index:10; display:flex; align-items:center;
  gap:20px; padding:10px 24px; background:color-mix(in srgb,var(--surface) 85%,transparent);
  backdrop-filter:blur(10px); border-bottom:1px solid var(--line); flex-wrap:wrap; }
.brand { display:flex; align-items:center; gap:8px; font-weight:700;
  letter-spacing:.2px; color:var(--fg); }
.brand:hover { text-decoration:none; }
.brand small { font-weight:500; color:var(--muted); }
.tabs { display:flex; gap:4px; flex-wrap:wrap; }
.tabs a { padding:6px 12px; border-radius:999px; color:var(--muted); font-weight:500; }
.tabs a:hover { background:var(--surface2); color:var(--fg); text-decoration:none; }
.tabs a.active { background:var(--accentSoft); color:var(--accent); }
.top .spacer { flex:1; }
.chip { display:inline-flex; align-items:center; gap:6px; font-size:12px;
  padding:3px 10px; border-radius:999px; border:1px solid var(--line);
  color:var(--muted); background:var(--surface); }
.dot { width:8px; height:8px; border-radius:50%; background:var(--ok);
  display:inline-block; }
.dot.warn { background:#f2c94c; } .dot.off { background:var(--muted); }

main { padding:24px; max-width:1320px; margin:0 auto; }
h1 { font-size:24px; line-height:1.25; margin:4px 0 16px; font-weight:700; }
h2 { font-size:16px; margin:28px 0 10px; font-weight:650; }
h3 { font-size:14px; margin:18px 0 6px; font-weight:600; color:var(--muted); }
.crumbs { color:var(--muted); font-size:13px; margin-bottom:2px; }
.crumbs a { color:var(--muted); }
.muted { color:var(--muted); }
.err { color:var(--danger); }
.row { display:flex; gap:12px; align-items:center; flex-wrap:wrap; }
.stack > * + * { margin-top:6px; }

/* cards */
.cards { display:grid; grid-template-columns:repeat(auto-fill,minmax(340px,1fr)); gap:16px; }
.card { background:var(--surface); border:1px solid var(--line); border-radius:var(--radius);
  padding:16px 18px; box-shadow:var(--shadow); }
.card h2, .card h3 { margin-top:0; }
.card-title { display:flex; align-items:center; gap:8px; font-size:16px; font-weight:650; }
.card .meta { color:var(--muted); font-size:13px; margin:2px 0 10px; }
.card .meta code { word-break:break-all; }
.panel { background:var(--surface); border:1px solid var(--line); border-radius:var(--radius);
  padding:16px 18px; box-shadow:var(--shadow); margin-bottom:16px; }
.kv { display:grid; grid-template-columns:max-content 1fr; gap:4px 14px; font-size:13px; }
.kv dt { color:var(--muted); } .kv dd { margin:0; }

/* controls */
button, .btn { font:inherit; font-weight:550; display:inline-flex; align-items:center;
  gap:6px; padding:6px 14px; border-radius:8px; border:1px solid var(--line);
  background:var(--surface); color:var(--fg); cursor:pointer; text-decoration:none;
  transition:background .12s,border-color .12s,box-shadow .12s; }
button:hover, .btn:hover { background:var(--surface2); text-decoration:none; }
button:focus-visible, .btn:focus-visible { outline:2px solid var(--accent); outline-offset:2px; }
.primary { background:var(--accent); border-color:var(--accent); color:var(--accentFg); }
.primary:hover { background:color-mix(in srgb,var(--accent) 88%,black); }
.danger { color:var(--danger); border-color:color-mix(in srgb,var(--danger) 45%,var(--line)); }
.danger:hover { background:color-mix(in srgb,var(--danger) 10%,var(--surface)); }
.small { padding:3px 10px; font-size:12.5px; }
input, select, textarea { font:inherit; color:var(--fg); background:var(--surface);
  border:1px solid var(--line); border-radius:8px; padding:6px 10px; }
input:focus, select:focus, textarea:focus { outline:none; border-color:var(--accent);
  box-shadow:0 0 0 3px var(--accentSoft); }
textarea { width:100%; font-family:var(--mono); font-size:13px; line-height:1.5; }
form.inline { display:inline; }
label { cursor:pointer; }
.field { display:flex; flex-direction:column; gap:4px; }
.field > span { font-size:12px; color:var(--muted); font-weight:550;
  text-transform:uppercase; letter-spacing:.4px; }
.grid { display:grid; grid-template-columns:repeat(auto-fill,minmax(190px,1fr)); gap:14px 18px; }

/* toggle switch: <label class=switch><input type=checkbox><i></i> text</label> */
.switch { display:inline-flex; align-items:center; gap:10px; }
.switch input { position:absolute; opacity:0; width:0; height:0; }
.switch i { width:36px; height:20px; border-radius:999px; background:var(--line);
  position:relative; transition:background .15s; flex:none; }
.switch i::after { content:""; position:absolute; top:2px; left:2px; width:16px;
  height:16px; border-radius:50%; background:#fff; transition:left .15s;
  box-shadow:0 1px 2px rgba(0,0,0,.3); }
.switch input:checked + i { background:var(--accent); }
.switch input:checked + i::after { left:18px; }
.switch input:focus-visible + i { outline:2px solid var(--accent); outline-offset:2px; }

/* chips as checkboxes: <label class=pick><input type=checkbox><span>x</span></label> */
.pick input { position:absolute; opacity:0; width:0; height:0; }
.pick span { display:inline-block; padding:4px 11px; border-radius:999px;
  border:1px solid var(--line); background:var(--surface); color:var(--muted);
  font-size:13px; user-select:none; }
.pick input:checked + span { background:var(--accentSoft); border-color:var(--accent);
  color:var(--accent); font-weight:600; }
.pick input:focus-visible + span { outline:2px solid var(--accent); outline-offset:1px; }
.picks { display:flex; flex-wrap:wrap; gap:6px; }

/* tables */
.table { overflow-x:auto; background:var(--surface); border:1px solid var(--line);
  border-radius:var(--radius); box-shadow:var(--shadow); }
table { border-collapse:collapse; width:100%; }
th { text-align:left; font-size:11.5px; text-transform:uppercase; letter-spacing:.5px;
  color:var(--muted); font-weight:600; background:var(--surface2); }
td, th { padding:8px 12px; border-bottom:1px solid var(--line); vertical-align:top; }
tr:last-child td { border-bottom:none; }
tbody tr:hover td { background:color-mix(in srgb,var(--surface2) 55%,transparent); }

.badge { display:inline-block; padding:1px 9px; border-radius:999px; font-size:12px;
  font-weight:600; white-space:nowrap; }
.legend { display:flex; flex-wrap:wrap; gap:6px; margin:10px 0 14px; }

/* calendar */
.cal { width:auto; border:none; }
.cal td, .cal th { padding:0; border:none; background:none; }
.cal tbody tr:hover td { background:none; }
.cal th.lvl { writing-mode:vertical-rl; transform:rotate(180deg); text-transform:none;
  letter-spacing:0; font-size:11px; font-weight:500; padding:6px 2px; white-space:nowrap; }
.cal td.day { padding:0 12px 0 0; font-variant-numeric:tabular-nums; white-space:nowrap;
  font-size:13px; }
.cal td.day.we a { color:var(--muted); }
.cal a.cell { display:block; width:20px; height:18px; margin:1.5px; border-radius:4px;
  border:1px solid color-mix(in srgb,var(--line) 60%,transparent);
  transition:transform .08s; }
.cal a.cell:hover { transform:scale(1.25); box-shadow:var(--shadow); }
.cal .gap td { height:8px; }
/* whole-deployment calendar: one row per day, newest first */
.calwrap { max-height:78vh; overflow:auto; }
.cal.all { border-collapse:separate; border-spacing:3px 2px; }
.cal.all thead th { position:sticky; top:0; z-index:1; background:var(--surface); }
.cal.all tr.day { cursor:pointer; }
.cal.all tr.day td.c { width:20px; height:16px; border-radius:4px;
  border:1px solid color-mix(in srgb,var(--line) 60%,transparent); }
.cal.all tr.day:hover td.c { filter:brightness(1.12); }
.cal.all tr.day:hover td.day a { text-decoration:underline; }
.cal.all tr.mon td { padding:12px 0 4px; font-weight:700; font-size:13px; }
.cal.all td.s-none { background:var(--surface2); }
.strip { display:flex; gap:2px; margin:8px 0 10px; }
.strip a { flex:1; height:22px; border-radius:3px; min-width:4px; }
.strip a:hover { outline:2px solid var(--fg); outline-offset:1px; }

/* code, logs, diffs */
pre { font-family:var(--mono); font-size:12.5px; line-height:1.55; background:var(--surface2);
  border:1px solid var(--line); border-radius:10px; padding:12px 14px; overflow:auto;
  max-height:70vh; margin:8px 0; }
pre.log { background:#0b0f14; color:#d6deeb; border-color:#1d2530; }
.diff { padding:0; } .diff div { padding:0 14px; white-space:pre; }
.diff .add { background:color-mix(in srgb,#22a06b 18%,transparent); }
.diff .del { background:color-mix(in srgb,#eb5757 18%,transparent); }
.diff .hunk { color:var(--muted); background:transparent; font-style:italic; }
.editor { display:grid; grid-template-columns:auto 1fr; border:1px solid var(--line);
  border-radius:10px; background:var(--surface); max-height:72vh; overflow:auto; }
.editor:focus-within { border-color:var(--accent); box-shadow:0 0 0 3px var(--accentSoft); }
.editor .gutter { padding:12px 10px 12px 12px; text-align:right; white-space:pre;
  font-family:var(--mono); font-size:13px; line-height:1.55; color:var(--muted);
  background:var(--surface2); border-right:1px solid var(--line); user-select:none; }
.editor .area { position:relative; min-width:0; }
.editor .hl, .editor textarea { margin:0; padding:12px 14px; border:0; border-radius:0;
  font-family:var(--mono); font-size:13px; line-height:1.55; white-space:pre-wrap;
  word-break:break-all; tab-size:2; background:transparent; max-height:none; }
.editor .hl { position:absolute; inset:0; pointer-events:none; overflow:hidden; }
.editor textarea { position:relative; display:block; width:100%; min-height:300px;
  resize:none; color:transparent; caret-color:var(--fg); overflow:hidden; box-shadow:none; }
.editor textarea::selection { background:color-mix(in srgb,var(--accent) 30%,transparent);
  color:transparent; }
.editor textarea:focus { box-shadow:none; }
.hl .k { color:var(--accent); font-weight:600; } .hl .s { color:#16a34a; }
.hl .n { color:#d97706; } .hl .b { color:#9f7aea; }
.hl .c { color:var(--muted); font-style:italic; }
pre.wrap { white-space:pre-wrap; word-break:break-word; }
img.ql { max-width:100%; border:1px solid var(--line); border-radius:10px;
  margin:4px 0 14px; background:#fff; }
details summary { cursor:pointer; color:var(--accent); }
.notice { padding:10px 14px; border-radius:10px; border:1px solid var(--line);
  background:var(--accentSoft); margin:0 0 16px; }
.notice.err { background:color-mix(in srgb,var(--danger) 12%,var(--surface));
  border-color:color-mix(in srgb,var(--danger) 40%,var(--line)); color:var(--fg); }
@media (max-width:640px) { main { padding:16px; } .top { padding:10px 16px; gap:10px; } }
"""
# state colours of the whole-deployment calendar, from STATE_COLORS
CSS += "".join(
    f".cal.all td.s-{st} {{ background:{bg}; }}\n"
    for st, (bg, _) in STATE_COLORS.items()
    if st is not None
)


TABS = [
    ("/", "Overview"),
    ("/jobs", "Jobs"),
    ("/queues", "Queues"),
    ("/schedule", "Schedule"),
]

#: small YAML editor without external files: line numbers, highlighting, Tab
EDITOR = r"""<script>
(()=>{
const e=s=>s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
function val(v){const t=v.trim();if(!t)return e(v);
 const c=/^-?\d+(\.\d+)?([eE][-+]?\d+)?$/.test(t)?'n':/^(true|false|null|~|yes|no)$/i.test(t)?'b':
  /^(".*"|'.*')$/.test(t)?'s':'';
 if(!c)return e(v);const i=v.indexOf(t);
 return e(v.slice(0,i))+'<span class='+c+'>'+e(t)+'</span>'+e(v.slice(i+t.length));}
function line(l){let code=l,com='';const m=l.match(/(^|\s)#.*$/);
 if(m){code=l.slice(0,m.index+m[1].length);com=l.slice(m.index+m[1].length);}
 let o;const k=code.match(/^(\s*(?:-\s+)?)([^:'"\s][^:'"]*?)(:)(\s.*|)$/);
 if(k)o=e(k[1])+'<span class=k>'+e(k[2])+'</span>'+e(k[3])+val(k[4]);
 else{const d=code.match(/^(\s*-\s+)(.*)$/);o=d?e(d[1])+val(d[2]):val(code);}
 return o+(com?'<span class=c>'+e(com)+'</span>':'');}
function hl(src){return src.split('\n').map(line).join('\n')+'\n';}
addEventListener('DOMContentLoaded',()=>{document.querySelectorAll('textarea.code').forEach(t=>{
 const w=document.createElement('div');w.className='editor';
 const g=document.createElement('div');g.className='gutter';
 const a=document.createElement('div');a.className='area';
 const p=document.createElement('pre');p.className='hl';p.setAttribute('aria-hidden','true');
 t.parentNode.insertBefore(w,t);a.append(p,t);w.append(g,a);
 t.setAttribute('spellcheck','false');t.setAttribute('wrap','soft');
 const up=()=>{p.innerHTML=hl(t.value);
  g.textContent=t.value.split('\n').map((_,i)=>i+1).join('\n');
  t.style.height='auto';t.style.height=t.scrollHeight+'px';};
 t.addEventListener('input',up);
 t.addEventListener('keydown',ev=>{if(ev.key==='Tab'&&!ev.shiftKey){ev.preventDefault();
  t.setRangeText('  ',t.selectionStart,t.selectionEnd,'end');up();}});
 up();});});
})();
</script>"""

#: kept for callers that still use the old name
CODEMIRROR = EDITOR


def esc(x):
    return html.escape("" if x is None else str(x))


def badge(state, text=None):
    bg, fg = STATE_COLORS.get(state, STATE_COLORS[None])
    return (
        f'<span class="badge" style="background:{bg};color:{fg}">'
        f"{esc(text or state)}</span>"
    )


def frame(path, title, body, mode, auth, extraHead=""):
    """Whole HTML page."""
    tabs = []
    for href, label in TABS:
        active = path == href if href == "/" else path.startswith(href)
        if href == "/" and path.startswith("/d/"):
            active = True
        tabs.append(
            f"<a href='{href}' class='{'active' if active else ''}'>{label}</a>"
        )
    if auth:
        tabs.append("<a href='/logout'>Log out</a>")
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>{esc(title)} · VISSS</title><style>{CSS}</style>{extraHead}</head>"
        "<body><header class='top'>"
        f"<a class='brand' href='/'>{LOGO} VISSS <small>processing</small></a>"
        f"<nav class='tabs'>{''.join(tabs)}</nav><span class='spacer'></span>"
        f"<span class='chip'><span class='dot'></span>{esc(mode)} mode</span>"
        f"</header><main>{body}</main></body></html>"
    )


def diffHtml(diff):
    """Unified diff with coloured lines."""
    lines = []
    for line in diff.splitlines():
        cls = ""
        if line.startswith("+") and not line.startswith("+++"):
            cls = "add"
        elif line.startswith("-") and not line.startswith("---"):
            cls = "del"
        elif line.startswith("@@"):
            cls = "hunk"
        lines.append(f"<div class='{cls}'>{esc(line) or ' '}</div>")
    return f"<pre class='diff'>{''.join(lines)}</pre>"
