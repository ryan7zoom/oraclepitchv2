"""
engine/v2/render.py

The v2 match dashboard, Apple-style glass.

Each match is one frosted card. Opened, it shows the safe-style bet builder
first (one combined bet, the combined chance as a ring), then the prediction,
the history-based form notes, the older goals/corners/cards builders and the
most-corners / most-cards table.
"""

from datetime import datetime
from html import escape
from typing import Dict, List

from engine.trends.names import display
from engine.v2.features import LEAGUE_NAMES

LIGHT = (
    "--bg:#f1f2ec;--ink:#14201b;--mute:#5a675f;--faint:#8c978f;"
    "--glass:#ffffff;--glass2:#ffffff;--inner:#f6f7f2;"
    "--edge:#dfe3d9;--hi:transparent;--line:#e3e6dd;"
    "--accent:#0f6b4f;--accent-soft:rgba(15,107,79,.10);--ok:#0f8a5f;--ok-soft:rgba(15,138,95,.12);"
    "--warn:#d9731a;--bad:#d64545;--track:#e2e6dc;--hole:#ffffff;"
    "--shadow:0 1px 0 rgba(20,32,27,.04),0 6px 20px rgba(20,32,27,.06);"
    "--pitch:#0f4d3a;--pitch2:#0b3a2c;--chalk:#f4f6ee;color-scheme:light"
)
DARK = (
    "--bg:#0a1310;--ink:#e9f0ea;--mute:#98a89e;--faint:#66756c;"
    "--glass:#111d18;--glass2:#14231d;--inner:#0e1915;"
    "--edge:#1f332a;--hi:transparent;--line:#1d3027;"
    "--accent:#5fd6a0;--accent-soft:rgba(95,214,160,.12);--ok:#5fd6a0;--ok-soft:rgba(95,214,160,.13);"
    "--warn:#f0a04b;--bad:#ff7b72;--track:#213a2f;--hole:#111d18;"
    "--shadow:0 1px 0 rgba(255,255,255,.03) inset,0 10px 30px rgba(0,0,0,.35);"
    "--pitch:#0d3a2c;--pitch2:#082a20;--chalk:#e9f0ea;color-scheme:dark"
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


def _pct(x: float) -> str:
    return f"{x * 100:.0f}%"


def _money(x: float) -> str:
    return f"{x:.2f}"


def _bar(r: Dict[str, float]) -> str:
    return (f'<div class="bar"><i style="width:{r["H"]*100:.1f}%;background:var(--accent)"></i>'
            f'<i style="width:{r["D"]*100:.1f}%;background:var(--faint)"></i>'
            f'<i style="width:{r["A"]*100:.1f}%;background:var(--warn)"></i></div>')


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
        chip = (f'<span class="mp {cls}" title="Opponent-adjusted chance for this match">'
                f'today {m*100:.0f}%</span>')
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
  {_safe_html(sh)}
  {_last5_html(card)}
  <div class="sec">Prediction</div>
  <div class="pick"><b>{escape(pick)}</b><br>
   Main total: {escape(main.label)} at {_pct(main.prob)}, fair {_money(main.fair)}</div>
  <div class="sec">Form</div>
  <div class="two">
   <div><div class="small"><b>Team</b></div>{team_notes or notes}</div>
   <div><div class="small"><b>Match total</b></div>{match_notes}</div>
  </div>
  <details class="more"><summary>Bet builder (goals, corners, cards)</summary><div class="inside">
  {_builder_html(best, f"Best {len(best.legs)}-leg same-game builder") if best.legs else ''}
  {_builder_html(safe, "Safer 3-leg version") if safe.legs and best.legs and len(safe.legs) < len(best.legs) else ""}
  </div></details>
  <div class="sec">Most corners / most cards</div>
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


def render(cards: List[dict], generated_at: datetime, data_through: str,
           model_source: str, warnings: List[str], tz_label: str = "GMT+8",
           record: dict = None, backtest: dict = None, best_parlays: list = None,
           best_trends: list = None) -> str:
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
        rec = (f'<details class="about glass"><summary>Live record since {escape(record["from"])}</summary>'
               f'<p>{record["n"]} graded matches, result {record["result_acc"]*100:.0f}%, '
               f'over 2.5 {record["over_acc"]*100:.0f}%, BTTS {record["btts_acc"]*100:.0f}%.</p></details>')
    bt = ""
    if backtest and backtest.get("summary", {}).get("ALL"):
        a = backtest["summary"]["ALL"]
        bt = (f'<details class="about glass"><summary>How good is this? '
              f'{a["n"]:,} walk-forward matches</summary>'
              f'<table><tr><th>Market</th><th>Model</th><th>League base</th><th>Closing market</th></tr>'
              f'<tr><td>1X2 log loss</td><td>{a["logloss"]:.3f}</td><td>{a["base"]:.3f}</td>'
              f'<td>{a["market"]:.3f}</td></tr>'
              f'<tr><td>Over/under 2.5</td><td>{a["over_logloss"]:.3f}</td><td>&ndash;</td>'
              f'<td>0.669</td></tr>'
              f'<tr><td>Both teams to score</td><td>{a.get("btts_logloss", 0):.3f}</td><td>&ndash;</td><td>&ndash;</td></tr>'
              f'<tr><td>Home team over 1.5</td><td>{a.get("team15_logloss", 0):.3f}</td><td>&ndash;</td><td>&ndash;</td></tr></table>'
              f'<div class="small">Lower is better. Totals are shrunk toward the league average to reduce overconfidence; '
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
{_trends_html(best_trends)}
{_parlays_html(best_parlays)}
<div class="chips">{chips}</div>
{''.join(parts)}
</div><script>{JS}</script></body></html>"""
