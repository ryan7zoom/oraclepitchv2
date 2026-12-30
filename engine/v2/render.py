"""
engine/v2/render.py

The v2 match dashboard, Apple-style glass.

Each match is one frosted card. Opened, it shows the safe-style bet builder
first (one combined bet, the combined chance as a ring), then the prediction,
the history-based form notes, the older goals/corners/shots builders and the
most-corners table. Cards are not used anywhere (too high-variance).
"""

import json
from datetime import datetime
from html import escape
from typing import Dict, List

from engine.trends.names import display
from engine.v2.features import LEAGUE_NAMES
from engine.v2 import picker

LIGHT = (
    "--bg:#f4f5ff;--ink:#14122e;--mute:#5b5878;--faint:#9391ad;"
    "--glass:#ffffff;--glass2:#ffffff;--inner:#f0f1fc;"
    "--edge:#e1e2f3;--hi:transparent;--line:#e6e7f5;"
    "--accent:#5b3df5;--accent-soft:rgba(91,61,245,.10);--ok:#059669;--ok-soft:rgba(5,150,105,.12);"
    "--warn:#d97706;--bad:#e11d48;--track:#e3e4f4;--hole:#ffffff;"
    "--home:#0891b2;--draw:#a8a6c0;--away:#e11d48;"
    "--shadow:0 1px 0 rgba(20,18,46,.04),0 8px 28px rgba(60,40,160,.09);"
    "--pitch:#2a1a8c;--pitch2:#120c4a;--chalk:#f6f5ff;color-scheme:light"
)
DARK = (
    "--bg:#07081a;--ink:#eceafc;--mute:#a09db8;--faint:#6d6a88;"
    "--glass:#101230;--glass2:#14173a;--inner:#0c0e26;"
    "--edge:#23265a;--hi:transparent;--line:#1d2050;"
    "--accent:#9d7bff;--accent-soft:rgba(157,123,255,.14);--ok:#34d399;--ok-soft:rgba(52,211,153,.14);"
    "--warn:#fbbf24;--bad:#fb7185;--track:#242859;--hole:#101230;"
    "--home:#22d3ee;--draw:#6d6a88;--away:#fb7185;"
    "--shadow:0 1px 0 rgba(255,255,255,.04) inset,0 14px 36px rgba(0,0,0,.45);"
    "--pitch:#241680;--pitch2:#0a0a2e;--chalk:#eceafc;color-scheme:dark"
)

BASE_CSS = """
*{box-sizing:border-box}
html{background:var(--bg)}
body{margin:0;color:var(--ink);background:var(--bg);min-height:100vh;
font:16px/1.55 'Instrument Sans',-apple-system,BlinkMacSystemFont,'Segoe UI',system-ui,Roboto,sans-serif;
-webkit-font-smoothing:antialiased;text-rendering:optimizeLegibility}
h1,h2,.teams,.t-title,.day{font-family:'Bricolage Grotesque','Instrument Sans',-apple-system,'Segoe UI',system-ui,sans-serif}
.wrap{max-width:820px;margin:0 auto;padding:0 16px 70px}
.glass{background:var(--glass);border:1px solid var(--edge);box-shadow:var(--shadow)}
:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
/* masthead: a pitch with its markings */
.mast{margin:0 -16px 22px;padding:34px 16px 26px;color:var(--chalk);position:relative;overflow:hidden;
background:linear-gradient(180deg,var(--pitch),var(--pitch2));border-bottom:1px solid rgba(255,255,255,.08)}
.mast::before{content:"";position:absolute;inset:0;opacity:.16;
background:radial-gradient(circle at 86% 50%,transparent 58px,#fff 59px,#fff 60px,transparent 61px),
linear-gradient(90deg,transparent calc(86% - .5px),#fff calc(86% - .5px),#fff calc(86% + .5px),transparent calc(86% + .5px)),
repeating-linear-gradient(90deg,rgba(255,255,255,.0) 0 70px,rgba(255,255,255,.07) 70px 140px)}
.mast-in{max-width:820px;margin:0 auto;position:relative;display:flex;justify-content:space-between;align-items:flex-end;gap:14px}
h1{margin:0;font-size:44px;line-height:1;letter-spacing:-.04em;font-weight:800}
.sub{color:rgba(244,246,238,.74);font-size:13.5px;margin:10px 0 0;max-width:46ch}
.stamp{display:inline-block;margin-top:14px;font-size:12.5px;padding:4px 12px;border:1px solid rgba(255,255,255,.28);border-radius:999px;color:var(--chalk)}
#theme{border-radius:999px;color:var(--chalk);background:rgba(255,255,255,.10);border:1px solid rgba(255,255,255,.28);
padding:8px 16px;font:inherit;font-size:13.5px;font-weight:600;cursor:pointer;white-space:nowrap;box-shadow:none}
#theme:hover{background:rgba(255,255,255,.18)}
.caption{color:var(--mute);font-size:13px;margin:12px 2px 0}
.chips{display:flex;gap:8px;overflow-x:auto;padding:18px 2px 6px;scrollbar-width:none}
.chips::-webkit-scrollbar{display:none}
.chips button{flex:none;border-radius:999px;color:var(--ink);padding:7px 15px;font:inherit;font-size:13.5px;font-weight:600;cursor:pointer;box-shadow:none}
.chips button.on{background:var(--pitch);border-color:var(--pitch);color:#fff}
.day{font-size:17px;font-weight:700;letter-spacing:-.02em;color:var(--ink);margin:26px 2px 10px;cursor:pointer;list-style:none;
display:flex;align-items:center;gap:10px;padding-bottom:8px;border-bottom:2px solid var(--ink)}
.day::-webkit-details-marker{display:none}
.day::before{content:'\\25B8';font-size:13px;color:var(--accent);transition:transform .15s}
.daygrp[open]>.day::before{transform:rotate(90deg)}
.daygrp>details.m:first-of-type{margin-top:14px}
.tl,.tm{margin:6px 0 0}
.tl>summary,.tm>summary{cursor:pointer;list-style:none;display:flex;gap:10px;align-items:baseline;flex-wrap:wrap;padding:9px 2px}
.tl>summary::-webkit-details-marker,.tm>summary::-webkit-details-marker{display:none}
.tl>summary b{font-size:1.02rem}.tm>summary b{font-size:.95rem}
.tl>summary span,.tm>summary span{color:var(--mute);font-size:.8rem}
.tm{margin-left:8px;border-left:2px solid var(--accent);padding-left:12px}
details.m{border-radius:14px;margin:0 0 12px;overflow:hidden;border-left:4px solid var(--pitch)}
details.m>summary{list-style:none;cursor:pointer;padding:16px 18px;display:grid;grid-template-columns:1fr auto;gap:6px 16px;align-items:center;position:relative}
details.m>summary::-webkit-details-marker{display:none}
details.m[open]>summary{background:var(--inner)}
.s-top{grid-column:1/-1;display:flex;align-items:center;gap:10px;font-size:13px;color:var(--mute);font-variant-numeric:tabular-nums}
.lg{font-weight:700;color:var(--accent);background:var(--accent-soft);padding:2px 10px;border-radius:6px;font-size:12px}
.teams{font-size:21px;line-height:1.2;font-weight:700;letter-spacing:-.025em}
.teams i{font-style:normal;color:var(--faint);font-weight:500;padding:0 6px;font-size:.8em}
.meta{display:flex;flex-wrap:wrap;gap:4px 14px;color:var(--mute);font-size:12.5px;margin-top:5px;align-items:center}
.fm{display:inline-flex;gap:3px;vertical-align:middle;margin:0 4px}
.fm b{width:9px;height:9px;border-radius:2px;display:inline-block;background:var(--track)}
.fm b.W{background:var(--ok)}.fm b.L{background:var(--bad)}.fm b.D{background:var(--faint)}
.pill{grid-row:2;grid-column:2;text-align:center;min-width:88px;padding:8px 12px;border-radius:10px;background:var(--ok-soft);border:1px solid var(--line)}
.pill b{display:block;font-size:23px;line-height:1.1;font-weight:800;letter-spacing:-.02em;color:var(--ok)}
.pill span{display:block;font-size:11.5px;color:var(--mute);margin-top:2px}
.bar{grid-column:1/-1;display:flex;height:6px;border-radius:3px;overflow:hidden;gap:2px;margin-top:8px}
.bar i{display:block}
.pcts{grid-column:1/-1;display:grid;grid-template-columns:repeat(3,1fr);font-size:12px;color:var(--mute)}
.pcts span:nth-child(2){text-align:center}.pcts span:nth-child(3){text-align:right}
.pcts b{font-weight:700;color:var(--ink);font-size:14px;margin-left:5px;font-variant-numeric:tabular-nums}
.body{padding:2px 18px 20px;border-top:1px solid var(--line)}
.sec{font-size:15px;font-weight:700;letter-spacing:-.01em;margin:24px 0 10px;padding-left:10px;border-left:3px solid var(--accent)}
.sec small{font-weight:400;color:var(--mute);font-size:12.5px;margin-left:6px}
.ticket{border-radius:12px;padding:16px;margin-top:16px;background:var(--glass);border:1px solid var(--edge);box-shadow:var(--shadow)}
.t-head{display:flex;align-items:center;gap:16px}
.ring{--p:0;width:80px;height:80px;flex:none;border-radius:50%;position:relative;display:grid;place-items:center;
background:conic-gradient(var(--ok) calc(var(--p)*1%),var(--track) 0)}
.ring::before{content:"";position:absolute;inset:8px;border-radius:50%;background:var(--hole)}
.ring span{position:relative;font-size:20px;font-weight:800;letter-spacing:-.02em;font-variant-numeric:tabular-nums}
.t-title{font-size:17px;font-weight:700;letter-spacing:-.02em}
.t-meta{display:flex;flex-wrap:wrap;gap:2px 14px;color:var(--mute);font-size:13.5px;margin-top:3px}
.t-meta b{color:var(--ink);font-weight:700}
.legs{list-style:none;margin:14px 0 0;padding:0;display:grid;gap:7px}
.legs li{--w:0%;display:flex;align-items:center;gap:10px;padding:10px 13px;border-radius:9px;border:1px solid var(--line);
background:linear-gradient(90deg,var(--ok-soft) var(--w),transparent 0),var(--inner);font-size:15px}
.legs .l{flex:1}
.legs .tag{font-size:11px;color:var(--mute);border:1px solid var(--line);border-radius:5px;padding:0 7px;line-height:18px}
.legs .p{font-weight:700;font-variant-numeric:tabular-nums}
.fine{color:var(--mute);font-size:12.5px;margin:12px 2px 0}
.fine.warn{color:var(--warn)}
.pick{border-radius:10px;padding:13px 15px;font-size:14.5px;background:var(--inner);border:1px solid var(--line)}
.pick b{font-weight:700}
.build{border-radius:10px;padding:14px 15px;margin:0 0 10px;background:var(--inner);border:1px solid var(--line)}
.build .bh{display:flex;justify-content:space-between;align-items:baseline;gap:8px;margin-bottom:8px}
.build .bh b{font-size:15px}
.build .joint{font-size:20px;font-weight:800;color:var(--ok)}
.leg{display:flex;gap:10px;align-items:baseline;padding:6px 0;border-top:1px solid var(--line);font-size:14px}
.leg .n{color:var(--faint);font-size:12px;min-width:16px}
.leg .l{flex:1}
.leg .p{font-weight:700;font-variant-numeric:tabular-nums}
.leg .h{color:var(--mute);font-size:12px;min-width:44px;text-align:right}
.small{color:var(--mute);font-size:12.5px;margin-top:8px}
.note-line{display:flex;gap:9px;align-items:baseline;padding:5px 0;font-size:14px}
.note-line .h{flex:none;min-width:46px;text-align:center;font-size:12px;font-weight:700;color:var(--ok);background:var(--ok-soft);border-radius:5px;padding:1px 6px;font-variant-numeric:tabular-nums}
table{width:100%;border-collapse:collapse;font-size:13.5px;margin:4px 0 10px;font-variant-numeric:tabular-nums}
td,th{padding:7px 4px;border-bottom:1px solid var(--line);text-align:right}
td:first-child,th:first-child{text-align:left}
th{color:var(--mute);font-weight:500}
.two{display:grid;grid-template-columns:1fr 1fr;gap:16px}
details.more>summary{cursor:pointer;color:var(--accent);font-size:13px;font-weight:600;margin-top:20px;list-style:none}
details.more>summary::-webkit-details-marker{display:none}
details.more>summary::before{content:"\\25B8";display:inline-block;margin-right:6px;transition:transform .15s}
details.more[open]>summary::before{transform:rotate(90deg)}
details.more .inside{margin-top:10px}
details.about{border-radius:12px;padding:13px 18px;margin:14px 0 0;color:var(--mute);font-size:13.5px}
details.about>summary{cursor:pointer;color:var(--ink);font-weight:600}
.bps-sec{border-radius:14px;padding:15px 18px;margin:14px 0 0;border-left:4px solid var(--accent)}
.bps-sec>summary{cursor:pointer;list-style:none;display:flex;align-items:baseline;gap:10px;flex-wrap:wrap}
.bps-sec>summary::-webkit-details-marker{display:none}
.bps-sec h2{font-size:1.2rem;margin:0;letter-spacing:-.025em}
.bps-sec small{color:var(--mute);font-size:.8rem}
.bp>summary{cursor:pointer;list-style:none;display:flex;align-items:center;gap:14px}
.bp>summary::-webkit-details-marker{display:none}
.bps{display:flex;flex-direction:column;gap:3px;font-size:.9rem;color:var(--mute)}
.bps b{color:var(--ink)}
.pg{margin-top:14px}.pgh{display:flex;flex-wrap:wrap;gap:2px 12px;align-items:baseline;margin-bottom:6px;font-size:.85rem;color:var(--mute)}
.pgh b{color:var(--ink);font-size:1rem}.pgj{margin-left:auto;color:var(--ok);font-weight:700}
.legs li b{margin-left:auto}
.tr{display:flex;align-items:center;gap:10px;padding:9px 0;border-top:1px solid var(--line);font-size:.95rem}
.tr .h{flex:none;min-width:52px;text-align:center;font-size:.8rem;font-weight:700;color:var(--ok);background:var(--ok-soft);border-radius:5px;padding:2px 6px;font-variant-numeric:tabular-nums}
.tr .tx{flex:1}.tr small{display:block;color:var(--mute);font-size:.78rem;margin-top:2px}
.mp{flex:none;font-size:.78rem;font-weight:700;border-radius:5px;padding:2px 8px}
.mp.ok{color:var(--ok);background:var(--ok-soft)}.mp.warn{color:#a85a10;background:rgba(217,115,26,.16)}
.split{display:grid;grid-template-columns:1fr 1px 1fr;gap:0 16px}
.vline{background:var(--line)}
.l5{display:flex;gap:8px;align-items:flex-start;padding:6px 0;font-size:.88rem;border-top:1px solid var(--line)}
.l5 .rc{flex:none;width:22px;height:22px;border-radius:4px;text-align:center;line-height:22px;font-size:.72rem;font-weight:700;color:#fff;background:var(--mute)}
.l5.rW .rc{background:#1b8a5e}.l5.rL .rc{background:#d64545}
.l5 .sc small{display:block;color:var(--mute);font-size:.72rem}
.xg{color:var(--mute);font-style:normal;font-size:.78rem}
@media(max-width:600px){.split{grid-template-columns:1fr 1px 1fr;gap:0 10px}.l5{font-size:.8rem}}
.foot{color:var(--mute);font-size:12.5px;margin:30px 4px 0}
.empty{border-radius:12px;padding:22px;color:var(--mute)}
@media(max-width:600px){h1{font-size:34px}.two{grid-template-columns:1fr}.teams{font-size:18px}
.pill{min-width:76px}.pill b{font-size:20px}.ring{width:72px;height:72px}.mast{padding-top:26px}.mast-in{flex-direction:column;align-items:flex-start}}
@media(prefers-reduced-motion:reduce){*{transition:none!important;scroll-behavior:auto!important}}
"""

CSS = (":root{" + LIGHT + "}"
       "@media (prefers-color-scheme:dark){:root:not([data-theme=light]){" + DARK + "}}"
       ":root[data-theme=dark]{" + DARK + "}" + BASE_CSS)

HEAD_JS = """(function(){try{var t=localStorage.getItem('op-theme');if(t)document.documentElement.setAttribute('data-theme',t)}catch(e){}})();"""

JS = """
(function(){
var r=document.documentElement,b=document.getElementById('theme');
function cur(){var t=r.getAttribute('data-theme');if(t)return t;
return(window.matchMedia&&matchMedia('(prefers-color-scheme: dark)').matches)?'dark':'light'}
function lab(){if(b)b.textContent=cur()==='dark'?'Light mode':'Dark mode'}
if(b)b.onclick=function(){var n=cur()==='dark'?'light':'dark';r.setAttribute('data-theme',n);
try{localStorage.setItem('op-theme',n)}catch(e){}lab()};lab();
function shut(){document.querySelectorAll('details').forEach(function(d){d.open=false})}
shut();window.addEventListener('pageshow',shut);
var lg='all';var btns=document.querySelectorAll('.chips button');
btns.forEach(function(x){x.onclick=function(){btns.forEach(function(y){y.classList.remove('on')});x.classList.add('on');
lg=x.dataset.l;document.querySelectorAll('details.m').forEach(function(m){m.style.display=(lg==='all'||m.dataset.league===lg)?'':'none'});
document.querySelectorAll('details.daygrp').forEach(function(g){var s=false;g.querySelectorAll('details.m').forEach(function(m){if(m.style.display!=='none')s=true});g.style.display=s?'':'none'})}});
})();
"""

DESIGN_CSS = """
/* masthead: aurora instead of pitch lines */
.mast{background:radial-gradient(60% 120% at 12% 0%,rgba(139,92,246,.55),transparent 60%),
radial-gradient(50% 110% at 92% 30%,rgba(34,211,238,.38),transparent 62%),
linear-gradient(180deg,var(--pitch),var(--pitch2));border-bottom:0}
.mast::before{background:radial-gradient(rgba(255,255,255,.22) 1px,transparent 1.5px) 0 0/22px 22px;opacity:.5}
h1{background:linear-gradient(90deg,#fff,#c9b8ff 55%,#7ee8fa);-webkit-background-clip:text;background-clip:text;color:transparent}
/* cards */
.glass{border-radius:18px}
details.m{transition:transform .15s ease,box-shadow .15s ease,border-color .15s ease}
details.m:hover{transform:translateY(-2px);border-color:var(--accent)}
details.m[open]{border-color:var(--accent);box-shadow:0 0 0 1px var(--accent),var(--shadow)}
.chips button.on{background:linear-gradient(135deg,#7c4dff,#22d3ee);border-color:transparent;color:#fff}
/* win / draw / away bar */
.bar{height:10px;border-radius:6px;gap:3px}.bar i{border-radius:6px}
.pcts span{position:relative}
.pcts span:nth-child(1) b{color:var(--home)}.pcts span:nth-child(3) b{color:var(--away)}
/* scoreline heat map */
.heat{display:grid;grid-template-columns:repeat(var(--n),1fr);gap:3px;max-width:360px;margin:8px 0 6px}
.hx{display:flex;align-items:center;justify-content:center;font-size:11px;color:var(--faint);font-weight:600}
.hc{aspect-ratio:1/.78;display:flex;align-items:center;justify-content:center;border-radius:7px;font-size:11px;font-weight:700;
font-variant-numeric:tabular-nums;color:var(--ink);background:color-mix(in srgb,var(--accent) var(--v),var(--inner))}
/* ticket cards and section accents */
.ticket,.bps-sec{border-left:3px solid var(--accent)}
.sec{letter-spacing:.08em;color:var(--accent)}
.tr .h{background:var(--accent-soft);color:var(--accent)}
"""
CSS = CSS + picker.CSS + ".tr .h.up{color:var(--ok);background:var(--ok-soft)}.tr .h.dn{color:var(--warn)}" + DESIGN_CSS
JS = JS + picker.JS


def _pct(x: float) -> str:
    return f"{x * 100:.0f}%"


def _money(x: float) -> str:
    return f"{x:.2f}"


def _bar(r: Dict[str, float]) -> str:
    return (f'<div class="bar"><i style="width:{r["H"]*100:.1f}%;background:var(--home)"></i>'
            f'<i style="width:{r["D"]*100:.1f}%;background:var(--draw)"></i>'
            f'<i style="width:{r["A"]*100:.1f}%;background:var(--away)"></i></div>')


def _heat(card: dict) -> str:
    """Scoreline heat map: how likely each exact score is (home goals down, away goals across)."""
    pred = card.get("pred")
    if pred is None:
        return ""
    g, n = pred.grid, min(6, len(pred.grid))
    mx = max(g[i][j] for i in range(n) for j in range(n)) or 1.0
    top = sorted(((g[i][j], i, j) for i in range(n) for j in range(n)), reverse=True)[:3]
    rows = ['<span class="hx"></span>' + "".join(f'<span class="hx">{j}</span>' for j in range(n))]
    for i in range(n):
        cells = ""
        for j in range(n):
            v = g[i][j]
            label = f"{v * 100:.0f}" if v >= 0.04 else ""
            cells += (f'<span class="hc" style="--v:{v / mx * 100:.0f}%" '
                      f'title="{i}-{j}: {v * 100:.1f}%">{label}</span>')
        rows.append(f'<span class="hx">{i}</span>{cells}')
    best = ", ".join(f"{i}\u2013{j} ({v * 100:.0f}%)" for v, i, j in top)
    return ('<div class="sec">Scoreline map</div>'
            f'<div class="heat" style="--n:{n + 1}">{"".join(rows)}</div>'
            f'<div class="small">{escape(card.get("home_name", ""))} goals down, '
            f'{escape(card.get("away_name", ""))} goals across. Most likely: {best}.</div>')


def _form_dots(s: str) -> str:
    dots = "".join(f'<b class="{c if c in "WDL" else ""}"></b>' for c in s if c.strip())
    return f'<span class="fm" aria-label="{escape(s)}">{dots}</span>' if dots else "–"


def _most_table(items) -> str:
    if not items:
        return ''
    body = "".join(f"<tr><td>{escape(x['label'])}</td><td>{_pct(x['prob'])}</td></tr>" for x in items)
    return f"<table>{body}</table>"


def _builder_html(slip, title: str) -> str:
    if not slip.legs:
        return ""
    legs = "".join(
        f'<div class="leg"><span class="n">{i+1}</span><span class="l">{escape(l.label)}</span>'
        f'<span class="h">{l.hit_text}</span><span class="p">{_pct(l.prob)}</span></div>'
        for i, l in enumerate(slip.legs))
    return (f'<div class="build"><div class="bh"><b>{escape(title)}</b>'
            f'<span class="joint">{_pct(slip.joint)}</span></div>{legs}'
            f'</div>')


def _safe_html(sh) -> str:
    """The safe-style builder: one combined bet, the combined chance as a ring."""
    if not sh:
        return ""
    pick = sh.get("pick")
    if pick is None or not pick.legs:
        return ''
    legs = "".join(
        f'<li style="--w:{l.prob*100:.1f}%"><span class="l">{escape(l.label)}</span>'
        + ('<span class="tag" title="From team form, not the model">form</span>' if l.source != "model" else "")
        + f'<span class="p">{_pct(l.prob)}</span></li>'
        for l in pick.legs)
    return (f'<div class="sec">Safe-style builder</div>'
            f'<div class="ticket"><div class="t-head">'
            f'<div class="ring" style="--p:{pick.joint*100:.1f}" role="img" aria-label="Combined chance {_pct(pick.joint)}">'
            f'<span>{_pct(pick.joint)}</span></div>'
            f'<div><div class="t-title">{len(pick.legs)}-leg builder</div>'
            f'<div class="t-meta"><span>Fair price <b>{_money(pick.fair)}</b></span>'
            f'<span>Combined chance <b>{_pct(pick.joint)}</b></span></div></div></div>'
            f'<ul class="legs">{legs}</ul>'
            f'</div>')


def _notes(items) -> str:
    return "".join(f'<div class="note-line"><span class="h">{escape(n.hit_text)}</span>'
                   f'<span>{escape(n.label)}</span></div>' for n in items)


def _xg(x) -> str:
    return f" <i class=\"xg\">({x:.2f} xG)</i>" if x is not None else ""


def _last5_col(team_raw: str, rows: list) -> str:
    if not rows:
        return ''
    out = []
    for g in rows:
        h, a = display(g["home"]), display(g["away"])
        hb = f"<b>{escape(h)}</b>" if g["home"] == team_raw else escape(h)
        ab = f"<b>{escape(a)}</b>" if g["away"] == team_raw else escape(a)
        out.append(
            f'<div class="l5 r{g["result"]}"><span class="rc">{g["result"]}</span>'
            f'<span class="sc">{hb} {g["gh"]}{_xg(g["xh"])} &ndash; {g["ga"]}{_xg(g["xa"])} {ab}'
            f'<small>{escape(g["date"])}</small></span></div>')
    return "".join(out)


def _last5_html(card: dict) -> str:
    l5 = card.get("last5")
    if not l5:
        return ""
    return (f'<details class="more"><summary>Last 5 games</summary><div class="inside">'
            f'<div class="split"><div><div class="small"><b>{escape(display(card["home"]))}</b></div>'
            f'{_last5_col(card["home"], l5["home"])}</div><div class="vline"></div>'
            f'<div><div class="small"><b>{escape(display(card["away"]))}</b></div>'
            f'{_last5_col(card["away"], l5["away"])}</div></div>'
            f'</div></details>')


def _trend_row(t: dict) -> str:
    m = t.get("model")
    chip = ""
    if m is not None:
        cls = "ok" if m >= 0.65 else "warn"
        chip = (f'<span class="mp {cls}" title="Opponent-adjusted chance for this match. Fair price = 1 / chance">'
                f'today {m*100:.0f}% &middot; fair {1/m:.2f}</span>') if m > 0 else ""
    return (f'<div class="tr"><span class="h">{t["hits"]}/{t["window"]}</span>'
            f'<span class="tx">{escape(t["text"])}<small>{escape(t.get("support") or t["label"])}</small></span>{chip}</div>')


def _trends_html(best) -> str:
    if not best:
        return ""
    out = []
    for i, day in enumerate(best):
        title = "Best trends today" if i == 0 else f"Best trends {day['date_label']}"
        n_tr = sum(len(m["trends"]) for lg in day["leagues"] for m in lg["matches"])
        leagues = []
        for lg in day["leagues"]:
            matches = "".join(
                f'<details class="tm"><summary><b>{escape(m["match"])}</b>'
                f'<span>{escape(str(m["kickoff"]))} &middot; {len(m["trends"])} trend{"s" if len(m["trends"]) != 1 else ""}</span></summary>'
                f'{"".join(_trend_row(t) for t in m["trends"])}</details>'
                for m in lg["matches"])
            leagues.append(
                f'<details class="tl"><summary><b>{escape(lg["league_name"])}</b>'
                f'<span>{len(lg["matches"])} match{"es" if len(lg["matches"]) != 1 else ""}</span></summary>{matches}</details>')
        out.append(
            f'<details class="bps-sec glass"><summary><h2>{escape(title)}</h2>'
            f'<small>{n_tr} trends</small></summary>'
            f'{"".join(leagues)}</details>')
    return "".join(out)


def _match_html(card: dict) -> str:
    p = card["pred"]
    home, away = display(card["home"]), display(card["away"])
    r = p.result()
    main = card["main_total"]
    pick = card.get("pick", "")
    notes = _notes(card["notes"])
    team_notes = _notes(card.get("team_form", []))
    match_notes = _notes(card.get("match_form", []))
    best = card["builder"]["best"]
    safe = card["builder"]["safe"]
    sh = card.get("shapes")
    sp = sh.get("pick") if sh else None
    pill = (f'<div class="pill"><b>{_pct(sp.joint)}</b><span>fair {_money(sp.fair)}</span></div>'
            if sp is not None and sp.legs else "")
    fm = card.get("form", {})
    return f"""
<details class="m glass" data-league="{escape(card['league'])}">
 <summary>
  <div class="s-top"><span class="lg">{escape(LEAGUE_NAMES.get(card['league'], card['league']))}</span><span>{escape(card['kickoff'])}</span></div>
  <div><div class="teams">{escape(home)}<i>v</i>{escape(away)}</div>
  <div class="meta"><span>Expected goals {p.lam_h:.2f} &ndash; {p.lam_a:.2f}</span><span>{escape(p.elo_source)}{' with xG' if p.xg_used else ''}</span>
  <span>Form{_form_dots(fm.get('home', ''))}&ndash;{_form_dots(fm.get('away', ''))}</span></div></div>
  {pill}
  {_bar(r)}
  <div class="pcts"><span>Home<b>{_pct(r['H'])}</b></span><span>Draw<b>{_pct(r['D'])}</b></span><span>Away<b>{_pct(r['A'])}</b></span></div>
 </summary>
 <div class="body">
  {_ctx_line(card)}
  {_heat(card)}
  {_safe_html(sh)}
  {picker.html(card)}
  {_last5_html(card)}
  <div class="sec">Prediction</div>
  <div class="pick"><b>{escape(pick)}</b><br>
   Main total: {escape(main.label)} at {_pct(main.prob)}, fair {_money(main.fair)}</div>
  <div class="sec">Form</div>
  <div class="two">
   <div><div class="small"><b>Team</b></div>{team_notes or notes}</div>
   <div><div class="small"><b>Match total</b></div>{match_notes}</div>
  </div>
  <details class="more"><summary>Bet builder (older version: goals, corners, shots)</summary><div class="inside">
  {_builder_html(best, f"Best {len(best.legs)}-leg same-game builder") if best.legs else ''}
  {_builder_html(safe, "Safer 3-leg version") if safe.legs and best.legs and len(safe.legs) < len(best.legs) else ""}
  </div></details>
  <div class="sec">Most corners</div>
  {_most_table(card.get('most', []))}
 </div>
</details>"""


def _parlay_html(p: dict, rank: int) -> str:
    games = []
    for g in p["games"]:
        legs = "".join(
            f'<li style="--w:{l["prob"]*100:.0f}%"><span>{escape(l["label"])}</span>'
            f'<b>{l["prob"]*100:.0f}%</b>'
            + ('<span class="tag">form + opponent</span>' if l["source"] != "model" else "")
            + "</li>" for l in g["legs"])
        games.append(
            f'<div class="pg"><div class="pgh"><b>{escape(g["label"])}</b>'
            f'<span>{escape(g["league_name"])} &middot; {escape(str(g["kickoff"]))}</span>'
            f'<span class="pgj">{g["joint"]*100:.0f}% &middot; fair {g["fair"]:.2f}</span></div>'
            f'<ul class="legs">{legs}</ul></div>')
    return (f'<details class="ticket bp"><summary>'
            f'<span class="ring" style="--p:{p["joint"]*100:.0f}"><span>{p["joint"]*100:.0f}%</span></span>'
            f'<span class="bps"><b>Parlay {rank}: {len(p["games"])} games, {p["n_legs"]} legs</b>'
            f'<span>Combined chance {p["joint"]*100:.1f}% &middot; fair price <b>{p["fair"]:.2f}</b></span></span>'
            f'</summary>{"".join(games)}</details>')


def _parlays_html(best) -> str:
    if not best:
        return ('<section class="bps-sec"><h2>Best parlays today</h2>'
                '<div class="empty glass">No parlays.</div></section>')
    out = []
    for i, day in enumerate(best):
        title = "Best parlays today" if i == 0 else f"Best parlays {day['date_label']}"
        body = "".join(_parlay_html(p, n + 1) for n, p in enumerate(day["parlays"]))
        out.append(
            f'<details class="bps-sec glass"><summary><h2>{escape(title)}</h2>'
            f'<small>{escape(day["date_label"])}</small></summary>'
            f'{body}</details>')
    return "".join(out)


def _radar_html(radar) -> str:
    if not radar:
        return ""
    rows = "".join(
        f'<div class="tr"><span class="h {"up" if r["gap"] > 0 else "dn"}">{r["gap"] * 100:+.0f}</span>'
        f'<span class="tx">{escape(r["label"])} <small>{escape(r["match"])} &middot; {escape(str(r["date"]))} {escape(str(r["kickoff"]))}'
        f' &middot; model {r["model"] * 100:.0f}% vs market {r["market"] * 100:.0f}%</small></span></div>'
        for r in radar)
    return ('<details class="bps-sec glass" open><summary><h2>Where the model and the market disagree</h2>'
            f'<small>{len(radar)} gaps</small></summary>'
            '<p class="caption">Points = model chance minus the bookmakers&rsquo; consensus (margin removed). '
            'Past gaps of 6+ points were usually the model being wrong (see &ldquo;Can I trust a price gap?&rdquo;). '
            'Treat a gap as &ldquo;check lineups and news&rdquo;, not &ldquo;bet it&rdquo;.</p>'
            f'{rows}</details>')


def _trust_html() -> str:
    """'Can I trust a price gap?' from data/v2/calibration.json (written by engine.v2.calibrate)."""
    try:
        with open("data/v2/calibration.json", encoding="utf-8") as f:
            c = json.load(f)
    except (OSError, ValueError):
        return ""
    bands = c.get("gap_bands") or []
    if not bands:
        return ""
    rows = "".join(
        f'<div class="tr"><span class="h">{b["lo"] * 100:.0f}+ pts</span><span class="tx">'
        f'Model said {b["model"] * 100:.0f}%, market said {b["market"] * 100:.0f}%, '
        f'<b>actually happened {b["actual"] * 100:.0f}%</b> <small>{b["n"]} outcomes</small></span></div>'
        for b in bands)
    sc = c.get("team_to_score") or []
    cal = "".join(f'<span class="mp">{b["lo"] * 100:.0f}-{b["hi"] * 100:.0f}%: said {b["model"] * 100:.0f}, '
                  f'got {b["actual"] * 100:.0f}</span> ' for b in sc)
    bl = {round(x["w"], 2): x["logloss"] for x in c.get("blend") or []}
    verdict = ""
    if 0.0 in bl and 1.0 in bl:
        verdict = (f'<p class="caption">Log loss on the same {c["n_market"]} matches: market alone {bl[0.0]:.3f}, '
                   f'model alone {bl[1.0]:.3f} (lower is better). Giving the model any weight made it worse.</p>')
    return ('<details class="bps-sec glass"><summary><h2>Can I trust a price gap?</h2>'
            f'<small>{c["n_market"]} past matches</small></summary>'
            '<p class="caption">When the model rated an outcome above the bookmakers&rsquo; closing price, '
            'who was right?</p>'
            f'{rows}{verdict}'
            '<p class="caption">Team to score 1+ is well calibrated, so those chances are fair to use: '
            f'{cal}</p>'
            '<p class="caption">Bookmaker margin is also built into every price (about 5% on match result and '
            'over/under 2.5, more on props), so a price a little under fair is normal, not a trap.</p></details>')


def _ctx_line(card: dict) -> str:
    rest = card.get("rest") or {}
    h, a = rest.get("home") or {}, rest.get("away") or {}
    bits = []
    if h and a:
        bits.append(f'League rest {h["days"]}d v {a["days"]}d')
        if h["n14"] >= 4 or a["n14"] >= 4:
            bits.append(f'games in 14 days {h["n14"]} v {a["n14"]}')
    m = card.get("market")
    if m:
        bits.append(f'Market {m["H"] * 100:.0f}/{m["D"] * 100:.0f}/{m["A"] * 100:.0f} ({m["books"]} books)')
    return f'<div class="small">{" &middot; ".join(bits)}</div>' if bits else ""


def render(cards: List[dict], generated_at: datetime, data_through: str,
           model_source: str, warnings: List[str], tz_label: str = "GMT+8",
           record: dict = None, backtest: dict = None, best_parlays: list = None,
           best_trends: list = None, radar: list = None) -> str:
    leagues = [lg for lg in LEAGUE_NAMES if any(c["league"] == lg for c in cards)]
    chips = '<button class="glass on" data-l="all">All</button>' + "".join(
        f'<button class="glass" data-l="{lg}">{escape(LEAGUE_NAMES[lg])}</button>' for lg in leagues)
    parts, day, open_day = [], None, False
    for c in sorted(cards, key=lambda c: (c["date"], c["kickoff"], c["league"], c["home"])):
        label = c.get("date_label", c["date"])
        if label != day:
            if open_day:
                parts.append("</details>")
            day, open_day = label, True
            parts.append(f'<details class="daygrp"><summary class="day">{escape(day)}</summary>')
        parts.append(_match_html(c))
    if open_day:
        parts.append("</details>")
    if not parts:
        parts.append('<div class="empty glass">No upcoming games.</div>')
    warn = (f'<details class="about glass"><summary>Notices ({len(warnings)})</summary>'
            + "".join(f'<p class="caption">{escape(w)}</p>' for w in warnings) + '</details>') if warnings else ""
    rec = ""
    if record and record.get("n"):
        ll_txt = f', log loss {record["logloss"]:.3f}' if "logloss" in record else ""
        br_txt = f', Brier {record["brier"]:.3f}' if "brier" in record else ""
        rec = (f'<details class="about glass"><summary>Live record since {escape(record["from"])}</summary>'
               f'<p>{record["n"]} graded matches, result {record["result_acc"]*100:.0f}%, '
               f'over 2.5 {record["over_acc"]*100:.0f}%, BTTS {record["btts_acc"]*100:.0f}%{ll_txt}{br_txt}.</p></details>')
    bt = ""
    if backtest and backtest.get("summary", {}).get("ALL"):
        a = backtest["summary"]["ALL"]
        mdl_cmp = a.get("model_on_market") if a.get("model_on_market") is not None else a["logloss"]
        bt = (f'<details class="about glass"><summary>How good is this? '
              f'{a["n"]:,} walk-forward matches</summary>'
              f'<table><tr><th>Market</th><th>Model</th><th>League base</th><th>Closing market</th></tr>'
              f'<tr><td>1X2 log loss (mkt subset)</td><td>{mdl_cmp:.3f}</td><td>{a["base"]:.3f}</td>'
              f'<td>{a["market"]:.3f}</td></tr>'
              f'<tr><td>Over/under 2.5</td><td>{a["over_logloss"]:.3f}</td><td>&ndash;</td>'
              f'<td>0.669</td></tr>'
              f'<tr><td>Both teams to score</td><td>{a.get("btts_logloss", 0):.3f}</td><td>&ndash;</td><td>&ndash;</td></tr>'
              f'<tr><td>Home team over 1.5</td><td>{a.get("team15_logloss", 0):.3f}</td><td>&ndash;</td><td>&ndash;</td></tr></table>'
              f'<div class="small">Lower is better. Uses a jointly fitted Dixon-Coles MLE model; '
              f'the model has not beaten the closing line yet.</div></details>')
    how = ('<details class="about glass"><summary>How to read this</summary>'
           '<p>Each percentage is the model&rsquo;s chance. The safe-style builder is the combination of 2 to 5 legs '
           'with the highest combined chance that still has a fair price of at least 1.25. The combined chance is '
           'measured on a correlated simulation of the same match, not multiplied. Legs marked <b>form</b> come from '
           'recent team rates, not the model. Form notes are historical hit rates such as <b>9/10</b>. '
           'Ratings refresh weekly; results, odds and injuries refresh daily.</p></details>')
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<meta name="color-scheme" content="light dark">
<title>OraclePitch</title><link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin><link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,600..800&family=Instrument+Sans:wght@400;500;600;700&display=swap" rel="stylesheet"><script>{HEAD_JS}</script><style>{CSS}</style></head>
<body><div class="wrap">
<header class="mast"><div class="mast-in"><div><h1>OraclePitch</h1>
<span class="stamp">Updated {generated_at.strftime('%a %d %b, %H:%M')} {escape(tz_label)}</span></div>
<button id="theme" class="glass">Dark mode</button></div></header>
{rec}
{_radar_html(radar)}
{_trust_html()}
{_trends_html(best_trends)}
{_parlays_html(best_parlays)}
<div class="chips">{chips}</div>
{''.join(parts)}
</div><script>{JS}</script></body></html>"""
