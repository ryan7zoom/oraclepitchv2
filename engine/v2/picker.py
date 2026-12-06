"""
engine/v2/picker.py

The "Pick your bets" panel on each match card.

Every market the model can price (plus the history-based corners / shots /
cards notes) becomes a tickable row with its chance, fair price and a one-line
"why". Ticking rows shows the combined chance and fair price live.

Maths, kept honest:
  * Goal-based legs (result, double chance, BTTS, totals, team totals) are
    combined EXACTLY: the browser sums the model's score grid over the scores
    where every ticked leg is true. Nothing is multiplied.
  * History-based legs (corners, shots, cards) are not in the score grid, so
    they are multiplied in as if independent. The panel says so.
"""

import json
from html import escape
from typing import Dict, List, Optional

from engine.trends.names import display

NEAR_CERTAIN = 0.85      # rows above this (or below LOW) are tucked away by default
LOW = 0.12
CUSHION = 1.05           # "look for" price = fair price x 1.05

TOTAL_SHOW = (1.5, 2.5, 3.5)
TEAM_OVER = (0.5, 1.5, 2.5)
TEAM_UNDER = (1.5, 2.5)


# ---------------------------------------------------------------- why lines

def _scored(rows: list, team_raw: str) -> List[tuple]:
    """(goals for, goals against) for each recent game, from the team's side."""
    out = []
    for g in rows or []:
        mine_home = g["home"] == team_raw
        out.append((g["gh"], g["ga"]) if mine_home else (g["ga"], g["gh"]))
    return out


def _count(pairs: List[tuple], fn) -> str:
    return f"{sum(1 for p in pairs if fn(p))}/{len(pairs)}" if pairs else ""


def _ctx(card: dict) -> dict:
    l5 = card.get("last5") or {}
    h = _scored(l5.get("home"), card["home"])
    a = _scored(l5.get("away"), card["away"])
    return {"h": h, "a": a, "hn": display(card["home"]), "an": display(card["away"])}


def _both(c: dict, fn, what: str) -> str:
    h, a = _count(c["h"], fn), _count(c["a"], fn)
    if not h or not a:
        return ""
    return f" {what}: {h} for {c['hn']}, {a} for {c['an']} in their last 5."


def _why_goal(m, pred, c: dict) -> str:
    lh, la = pred.lam_h, pred.lam_a
    k, side, line = m.kind, m.side, m.line
    if k == "btts":
        yes = side == "Y"
        base = f"Model expects {lh:.1f}\u2013{la:.1f} goals."
        if yes:
            return base + _both(c, lambda p: p[0] > 0 and p[1] > 0, "Both scored")
        return base + _both(c, lambda p: not (p[0] > 0 and p[1] > 0), "At least one side failed to score")
    if k == "total":
        base = f"Model expects {lh + la:.1f} goals in total."
        if side == "over":
            return base + _both(c, lambda p: p[0] + p[1] > line, f"Over {line:g} landed")
        return base + _both(c, lambda p: p[0] + p[1] < line, f"Under {line:g} landed")
    if k == "team":
        s, direction = side.split(":")
        name = c["hn"] if s == "home" else c["an"]
        lam = lh if s == "home" else la
        pairs = c["h"] if s == "home" else c["a"]
        base = f"Model expects {name} to score {lam:.1f}."
        if pairs:
            n = sum(1 for p in pairs if (p[0] > line) == (direction == "over"))
            base += f" Hit in {n}/{len(pairs)} of their last games."
        return base
    if k == "result":
        gap = lh - la
        lead = c["hn"] if gap > 0 else c["an"]
        return f"Model expects {lh:.1f}\u2013{la:.1f}; it rates {lead} ahead by {abs(gap):.2f} goals."
    if k == "dc":
        return f"Combines two of the three results. Model expects {lh:.1f}\u2013{la:.1f}."
    return ""


def _why_form(n) -> str:
    bits = []
    if n.hit_text:
        bits.append(f"Landed {n.hit_text} in recent games.")
    bits.append(f"Opponent-adjusted simulation chance {n.prob * 100:.0f}%.")
    return " ".join(bits)


# ---------------------------------------------------------------- legs

def _predicate(m) -> Optional[dict]:
    k, side, line = m.kind, m.side, m.line
    if k == "result":
        return {"t": "res", "s": side}
    if k == "dc":
        return {"t": "dc", "s": side}
    if k == "btts":
        return {"t": "btts", "s": side}
    if k == "total":
        return {"t": "tot", "o": side, "l": line}
    if k == "team":
        s, o = side.split(":")
        return {"t": "team", "s": s, "o": o, "l": line}
    return None


def _wanted(m) -> bool:
    if m.kind in ("result", "dc", "btts"):
        return True
    if m.kind == "total":
        return m.line in TOTAL_SHOW
    if m.kind == "team":
        s, o = m.side.split(":")
        return m.line in (TEAM_OVER if o == "over" else TEAM_UNDER)
    return False


GROUPS = [("result", "Result"), ("goals", "Goals"), ("team", "Team goals"),
          ("halves", "Halves (league second-half share; combined as if independent)"),
          ("form", "Corners and shots (from recent form)")]


def _market_p(m, mk: Optional[dict]) -> Optional[float]:
    """The bookmakers' consensus chance for this exact market, if they price it."""
    if not mk:
        return None
    if m.kind == "result":
        return mk.get(m.side)
    if m.kind == "dc":
        return {"1X": mk["H"] + mk["D"], "X2": mk["A"] + mk["D"], "12": mk["H"] + mk["A"]}[m.side]
    if m.kind == "total" and m.line == 2.5:
        return mk.get("over25" if m.side == "over" else "under25")
    return None


def build_legs(card: dict) -> List[dict]:
    pred = card["pred"]
    c = _ctx(card)
    mk = card.get("market")
    legs = []
    for m in card.get("markets") or []:
        if not _wanted(m):
            continue
        pr = _predicate(m)
        if pr is None:
            continue
        grp = {"result": "result", "dc": "result", "btts": "goals",
               "total": "goals", "team": "team"}[m.kind]
        legs.append({"g": grp, "label": m.label, "p": float(m.prob), "pred": pr,
                     "why": _why_goal(m, pred, c), "mkt": _market_p(m, mk),
                     "slot": m.kind if m.kind in ("result", "dc") else None})
    for h in card.get("halves") or []:
        legs.append({"g": "halves", "label": h["label"], "p": float(h["prob"]), "pred": None,
                     "why": h["why"], "slot": h["slot"]})
    for n in (card.get("team_form") or []) + (card.get("match_form") or []):
        legs.append({"g": "form", "label": n.label, "p": float(n.prob), "pred": None,
                     "why": _why_form(n), "hit": n.hit_text,
                     "slot": f"{n.stat}:{n.subject or 'match'}"})
    return legs


# ---------------------------------------------------------------- html

def _row(i: int, l: dict) -> str:
    p = l["p"]
    fair = 1.0 / p if p > 0 else 999.0
    dim = p >= NEAR_CERTAIN or p <= LOW
    mp = l.get("mkt")
    mkt = (f'<i class="pk-mkt {"pk-up" if p - mp >= 0.05 else "pk-dn" if mp - p >= 0.05 else ""}">'
           f'market {mp * 100:.0f}%</i>') if mp else ""
    hit = f'<span class="pk-hit">{escape(l["hit"])}</span>' if l.get("hit") else ""
    return (f'<label class="pk-row{" pk-dim" if dim else ""}">'
            f'<input type="checkbox" data-i="{i}">'
            f'<span class="pk-main"><span class="pk-lab">{escape(l["label"])}{hit}</span>'
            f'<small>{escape(l["why"])}</small></span>'
            f'<span class="pk-nums"><b>{p * 100:.0f}%</b><i>fair {fair:.2f}</i>{mkt}</span></label>')


def html(card: dict) -> str:
    if not card.get("pred") or not card.get("markets"):
        return ""
    legs = build_legs(card)
    if not legs:
        return ""
    grid = [[round(float(x), 5) for x in row] for row in card["pred"].grid]
    payload = {"grid": grid, "cushion": CUSHION,
               "legs": [{"p": round(l["p"], 4), "pred": l["pred"], "slot": l["slot"]} for l in legs]}
    body = []
    for key, title in GROUPS:
        rows = [(i, l) for i, l in enumerate(legs) if l["g"] == key]
        if not rows:
            continue
        body.append(f'<div class="pk-grp">{escape(title)}</div>'
                    + "".join(_row(i, l) for i, l in rows))
    data = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")
    return (
        '<div class="sec">Pick your bets</div>'
        '<div class="pk" data-pk>'
        '<div class="pk-bar"><span>Tick any rows. The combined chance and fair price update below.</span>'
        '<button type="button" class="pk-toggle">Show near-certain and long shots</button></div>'
        f'{"".join(body)}'
        '<div class="pk-sum" aria-live="polite">'
        '<div class="pk-empty">Nothing ticked yet.</div>'
        '<div class="pk-res" hidden>'
        '<div class="pk-big"><div><small>Combined chance</small><b class="pk-joint"></b></div>'
        '<div><small>Fair price</small><b class="pk-fair"></b></div>'
        '<div><small>Look for</small><b class="pk-look"></b></div></div>'
        '<div class="pk-msg"></div>'
        '<button type="button" class="pk-clear">Clear</button>'
        '</div></div>'
        '<div class="small pk-note">Goal-based rows are combined exactly from the model\u2019s score grid. '
        'Halves, corners and shots rows are multiplied as if independent, '
        'so treat any bet that includes them as rough. &ldquo;Look for&rdquo; is the fair price plus a 5% cushion: if your bookmaker pays less than the fair price, skip it.</div>'
        f'<script type="application/json" class="pk-data">{data}</script>'
        '</div>')


CSS = """
.pk{display:flex;flex-direction:column;gap:2px}
.pk-bar{display:flex;gap:10px;align-items:center;justify-content:space-between;font-size:12px;color:var(--mute);margin-bottom:6px}
.pk-bar button,.pk-clear{font:inherit;font-size:12px;border:1px solid var(--edge);background:var(--inner);color:var(--ink);border-radius:999px;padding:5px 10px;cursor:pointer;white-space:nowrap}
.pk-grp{font-size:11px;letter-spacing:.06em;text-transform:uppercase;color:var(--faint);margin:10px 0 2px}
.pk-row{display:flex;gap:10px;align-items:flex-start;padding:9px 8px;border-radius:12px;cursor:pointer;border:1px solid transparent}
.pk-row:hover{background:var(--inner)}
.pk-row:has(input:checked){background:var(--accent-soft);border-color:var(--accent)}
.pk-row input{margin-top:3px;accent-color:var(--accent);width:18px;height:18px;flex:none}
.pk-main{flex:1;min-width:0;display:flex;flex-direction:column;gap:2px}
.pk-lab{font-size:14px;font-weight:600}
.pk-hit{margin-left:8px;font-size:11px;font-weight:600;color:var(--accent)}
.pk-main small{font-size:12px;line-height:1.35;color:var(--mute)}
.pk-nums{display:flex;flex-direction:column;align-items:flex-end;flex:none}
.pk-nums b{font-size:15px}.pk-nums i{font-style:normal;font-size:11px;color:var(--mute)}
.pk:not(.pk-all) .pk-dim:not(:has(input:checked)){display:none}
.pk-sum{position:sticky;bottom:8px;margin-top:10px;background:var(--glass);border:1px solid var(--edge);border-radius:16px;padding:12px;box-shadow:var(--shadow)}
.pk-empty{font-size:13px;color:var(--mute)}
.pk-big{display:flex;gap:18px;flex-wrap:wrap}
.pk-big small{display:block;font-size:11px;color:var(--mute)}.pk-big b{font-size:22px}
.pk-msg{font-size:12px;color:var(--warn);margin-top:6px}.pk-msg:empty{display:none}
.pk-clear{margin-top:10px}
.pk-note{margin-top:8px}
.pk-mkt{font-style:normal;font-size:11px;color:var(--faint)}.pk-up{color:var(--ok)!important;font-weight:600}.pk-dn{color:var(--warn)!important}
"""

JS = """
(function(){
function ev(pr,i,j){
 switch(pr.t){
  case 'res':return pr.s==='H'?i>j:pr.s==='A'?j>i:i===j;
  case 'dc':return pr.s==='1X'?i>=j:pr.s==='X2'?j>=i:i!==j;
  case 'btts':return pr.s==='Y'?(i>0&&j>0):!(i>0&&j>0);
  case 'tot':return pr.o==='over'?(i+j>pr.l):(i+j<pr.l);
  case 'team':var g=pr.s==='home'?i:j;return pr.o==='over'?g>pr.l:g<pr.l;
 }return true}
function calc(root){
 var d=root._pk;if(!d){d=root._pk=JSON.parse(root.querySelector('.pk-data').textContent)}
 var on=[].slice.call(root.querySelectorAll('.pk-row input:checked')).map(function(x){return d.legs[+x.dataset.i]});
 var empty=root.querySelector('.pk-empty'),res=root.querySelector('.pk-res');
 if(!on.length){empty.hidden=false;res.hidden=true;return}
 var goal=on.filter(function(l){return l.pred}),form=on.filter(function(l){return !l.pred});
 var p=1,msg='';
 if(goal.length){var s=0;for(var i=0;i<d.grid.length;i++)for(var j=0;j<d.grid[i].length;j++){
   var ok=true;for(var k=0;k<goal.length;k++){if(!ev(goal[k].pred,i,j)){ok=false;break}}if(ok)s+=d.grid[i][j]}p=s}
 var seen={},dup=false;form.forEach(function(l){p*=l.p;if(l.slot){if(seen[l.slot])dup=true;seen[l.slot]=1}});
 var sl={};goal.forEach(function(l){if(l.slot==='result'||l.slot==='dc'){sl[l.slot]=(sl[l.slot]||0)+1}});
 if(p<=0.0005){msg='These legs can\\u2019t all happen together.'}
 else if(dup){msg='Two form rows cover the same stat; their chances overlap, so the total is understated.'}
 else if(form.length&&goal.length){msg='Includes form rows, multiplied as if independent: rough.'}
 else if(form.length>1){msg='Form rows multiplied as if independent: rough.'}
 root._joint=p;
 empty.hidden=true;res.hidden=false;
 var fair=p>0?1/p:0;
 res.querySelector('.pk-joint').textContent=(p*100).toFixed(p<0.1?1:0)+'%';
 res.querySelector('.pk-fair').textContent=p>0?fair.toFixed(2):'\\u2013';
 res.querySelector('.pk-look').textContent=p>0?(fair*d.cushion).toFixed(2)+'+':'\\u2013';
 res.querySelector('.pk-msg').textContent=msg;
 }
document.addEventListener('change',function(e){var r=e.target.closest&&e.target.closest('[data-pk]');if(r&&e.target.matches('.pk-row input'))calc(r)});
document.addEventListener('click',function(e){
 var r=e.target.closest&&e.target.closest('[data-pk]');if(!r)return;
 if(e.target.matches('.pk-toggle')){r.classList.toggle('pk-all');e.target.textContent=r.classList.contains('pk-all')?'Hide near-certain and long shots':'Show near-certain and long shots'}
 if(e.target.matches('.pk-clear')){r.querySelectorAll('.pk-row input').forEach(function(x){x.checked=false});calc(r)}});
})();
"""
