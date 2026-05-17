#!/usr/bin/env python3
"""
Teutonic SN3 dashboard analytics: fetch dashboard.json, summarize kings, reigns,
challenge outcomes, and weight/emission estimates. Writes HTML or text report.
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from typing import Any, Iterator


DEFAULT_URL = "https://s3.hippius.com/teutonic-sn3/dashboard.json"

# Subnet uses a **top-K** weight set (dashboard shows K=5 kings / miners). Each accepted
# challenge is treated as one crown; "winning time" units = K × (lifetime accepted wins)
# (rough model: each crown keeps you in the winner window until K more sovereigns claim).
WINNER_TOP_SLOTS = 5


def fetch_dashboard(url: str, timeout: float = 60.0) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"User-Agent": "teutonic-analyze/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read()
    return json.loads(raw.decode("utf-8"))


def parse_ts(s: str | None) -> datetime | None:
    if not s:
        return None
    s = s.replace("Z", "+00:00")
    try:
        t = datetime.fromisoformat(s)
    except ValueError:
        return None
    if t.tzinfo is None:
        t = t.replace(tzinfo=timezone.utc)
    return t


def iter_king_chain(king: dict[str, Any] | None) -> Iterator[dict[str, Any]]:
    """Walk linked previous_king from current monarch backward in time."""
    while king:
        yield king
        king = king.get("previous_king")


def reign_rows_from_king(
    king: dict[str, Any], now: datetime | None = None
) -> list[dict[str, Any]]:
    """One row per monarch in chain: start, end (exclusive of next crowning), duration."""
    now = now or datetime.now(timezone.utc)
    chain = list(iter_king_chain(king))
    rows: list[dict[str, Any]] = []
    for i, k in enumerate(chain):
        start = parse_ts(k.get("crowned_at"))
        if i == 0:
            end = now
        else:
            end = parse_ts(chain[i - 1].get("crowned_at"))
        duration_s = None
        if start and end:
            duration_s = max(0.0, (end - start).total_seconds())
        rows.append(
            {
                "reign_number": k.get("reign_number"),
                "hotkey": k.get("hotkey", "")[:20] + "…",
                "hotkey_full": k.get("hotkey"),
                "hf_repo": k.get("hf_repo") or "—",
                "crowned_at": k.get("crowned_at"),
                "start": start,
                "end": end,
                "duration_hours": duration_s / 3600 if duration_s is not None else None,
                "challenge_id": k.get("challenge_id"),
            }
        )
    return rows


def hf_account(repo: str | None) -> str:
    """Hugging Face namespace (user or org) — first path segment of `namespace/model-name`."""
    if not repo or "/" not in str(repo):
        return "unknown"
    return str(repo).split("/", 1)[0].strip() or "unknown"


def build_hotkey_to_coldkey(data: dict[str, Any]) -> dict[str, str]:
    """Map miner hotkey → coldkey from king_chain (authoritative for top-5) and latest history row."""
    m: dict[str, str] = {}
    for row in data.get("king_chain") or []:
        hk, ck = row.get("hotkey"), row.get("coldkey")
        if hk and ck:
            m[str(hk)] = str(ck)
    for h in data.get("history") or []:
        hk, ck = h.get("hotkey"), h.get("coldkey")
        if hk and ck:
            m[str(hk)] = str(ck)
    return m


def build_hotkey_rates_from_king_chain(data: dict[str, Any]) -> dict[str, dict[str, float | None]]:
    """Per-hotkey emission rates while in the current top-weight set (king_chain)."""
    out: dict[str, dict[str, float | None]] = {}
    for row in data.get("king_chain") or []:
        hk = row.get("hotkey")
        if not hk:
            continue
        out[str(hk)] = {
            "usd_per_hour": _as_float(row.get("usd_per_hour")),
            "alpha_per_hour": _as_float(row.get("alpha_per_hour")),
            "tao_per_hour": _as_float(row.get("tao_per_hour")),
        }
    return out


def _as_float(x: Any) -> float | None:
    if x is None:
        return None
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def compute_reign_incentives(data: dict[str, Any]) -> dict[str, Any]:
    """
    Estimate USD / α / τ received per monarch reign.

    Uses each monarch's row in `king_chain` when still in the top-weight set; otherwise
    falls back to the mean rate across the current top-5 (snapshot). Top-5 rotates; the
    dashboard does not include historical rates, so long-past reigns are rough.
    """
    king = data.get("king") or {}
    now = parse_ts(str(data.get("updated_at"))) or datetime.now(timezone.utc)
    reigns = reign_rows_from_king(king, now=now)
    hk_ck = build_hotkey_to_coldkey(data)
    rates = build_hotkey_rates_from_king_chain(data)

    usd_h_list = [r["usd_per_hour"] for r in rates.values() if r.get("usd_per_hour") is not None]
    alpha_h_list = [r["alpha_per_hour"] for r in rates.values() if r.get("alpha_per_hour") is not None]
    tao_h_list = [r["tao_per_hour"] for r in rates.values() if r.get("tao_per_hour") is not None]
    mean_usd_h = sum(usd_h_list) / len(usd_h_list) if usd_h_list else 0.0
    mean_alpha_h = sum(alpha_h_list) / len(alpha_h_list) if alpha_h_list else 0.0
    mean_tao_h = sum(tao_h_list) / len(tao_h_list) if tao_h_list else 0.0

    by_ck: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"usd": 0.0, "alpha": 0.0, "tao": 0.0, "hours": 0.0, "reigns": 0, "orgs": set()}
    )
    by_org: dict[str, dict[str, float]] = defaultdict(
        lambda: {"usd": 0.0, "alpha": 0.0, "tao": 0.0, "hours": 0.0}
    )

    details: list[dict[str, Any]] = []
    for r in reigns:
        hk = r.get("hotkey_full") or ""
        ck = hk_ck.get(hk) or "unknown"
        repo = r.get("hf_repo") or ""
        org = hf_account(repo)
        dur = r.get("duration_hours")
        if dur is None:
            continue

        rt = rates.get(hk)
        if rt and rt.get("usd_per_hour") is not None:
            usd_h = float(rt["usd_per_hour"])
            alpha_h = float(rt["alpha_per_hour"] or mean_alpha_h)
            tao_h = float(rt["tao_per_hour"] or mean_tao_h)
            fallback = False
        else:
            usd_h, alpha_h, tao_h = mean_usd_h, mean_alpha_h, mean_tao_h
            fallback = True

        usd = dur * usd_h
        alpha = dur * alpha_h
        tao = dur * tao_h

        e = by_ck[ck]
        e["usd"] += usd
        e["alpha"] += alpha
        e["tao"] += tao
        e["hours"] += dur
        e["reigns"] += 1
        e["orgs"].add(org)

        o = by_org[org]
        o["usd"] += usd
        o["alpha"] += alpha
        o["tao"] += tao
        o["hours"] += dur

        details.append(
            {
                "reign_number": r.get("reign_number"),
                "hotkey": hk,
                "coldkey": ck,
                "hf_org": org,
                "hf_repo": repo,
                "hours": dur,
                "usd": usd,
                "alpha": alpha,
                "tao": tao,
                "rate_fallback": fallback,
            }
        )

    coldkey_rows = []
    for ck, v in sorted(by_ck.items(), key=lambda x: x[1]["usd"], reverse=True):
        coldkey_rows.append(
            {
                "coldkey": ck,
                "usd": v["usd"],
                "alpha": v["alpha"],
                "tao": v["tao"],
                "hours": v["hours"],
                "reigns": v["reigns"],
                "hf_orgs": sorted(v["orgs"]),
            }
        )

    org_rows = []
    for org, v in sorted(by_org.items(), key=lambda x: x[1]["usd"], reverse=True):
        org_rows.append({"hf_org": org, **v})

    return {
        "by_coldkey": coldkey_rows,
        "by_hf_org": org_rows,
        "reign_details": details,
        "mean_top5_usd_per_h": mean_usd_h,
        "mean_top5_alpha_per_h": mean_alpha_h,
        "mean_top5_tao_per_h": mean_tao_h,
        "rates_known_hotkeys": sorted(rates.keys()),
    }


def count_accepted_wins_by_coldkey(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Successful challenges (accepted) per coldkey — maps via history rows only."""
    c = Counter()
    for h in history:
        if not h.get("accepted"):
            continue
        ck = h.get("coldkey")
        if ck:
            c[str(ck)] += 1
    rows = [{"coldkey": ck, "accepted_wins": n} for ck, n in c.items()]
    rows.sort(key=lambda x: x["accepted_wins"], reverse=True)
    return rows


def coldkey_accepted_wins_map(
    history: list[dict[str, Any]], hk_ck: dict[str, str]
) -> dict[str, int]:
    """Lifetime accepted-win count per coldkey (fills missing coldkey via hotkey map)."""
    w: Counter[str] = Counter()
    for h in history:
        if not h.get("accepted"):
            continue
        ck = h.get("coldkey") or hk_ck.get(str(h.get("hotkey") or ""))
        if ck:
            w[str(ck)] += 1
    return dict(w)


def compute_coldkey_overview(data: dict[str, Any]) -> list[dict[str, Any]]:
    """
    Per coldkey from **history**: submits, successes, success rate, primary HF namespace
    (from challenger_repo), and winning_total_times = WINNER_TOP_SLOTS × success_count.
    """
    history = data.get("history") or []
    hk_ck = build_hotkey_to_coldkey(data)
    submits: Counter[str] = Counter()
    wins: Counter[str] = Counter()
    ns_from_repo: dict[str, Counter[str]] = defaultdict(Counter)

    for h in history:
        hk = h.get("hotkey")
        ck = h.get("coldkey") or (hk_ck.get(str(hk)) if hk else None)
        if not ck:
            continue
        ck = str(ck)
        submits[ck] += 1
        if h.get("accepted"):
            wins[ck] += 1
        cr = h.get("challenger_repo")
        if cr:
            ns_from_repo[ck][hf_account(str(cr))] += 1

    rows: list[dict[str, Any]] = []
    for ck, st in submits.items():
        wc = wins.get(ck, 0)
        ns_c = ns_from_repo.get(ck, Counter())
        primary = ns_c.most_common(1)[0][0] if ns_c else "—"
        rows.append(
            {
                "coldkey": ck,
                "hf_name": primary,
                "success_rate": wc / st if st else 0.0,
                "success_count": wc,
                "submit_total": st,
                "winning_total_times": WINNER_TOP_SLOTS * wc,
            }
        )
    rows.sort(
        key=lambda r: (r["success_count"], r["success_rate"], r["submit_total"]),
        reverse=True,
    )
    return rows


def compute_reign_winner_table(data: dict[str, Any], now: datetime) -> list[dict[str, Any]]:
    """
    One row per monarch in the embedded chain, ascending by reign #.
    winning_total_times uses lifetime success_count for that coldkey (same as overview).
    """
    king = data.get("king") or {}
    hk_ck = build_hotkey_to_coldkey(data)
    wins_map = coldkey_accepted_wins_map(data.get("history") or [], hk_ck)
    reigns = reign_rows_from_king(king, now=now)
    ordered = sorted(reigns, key=lambda x: x.get("reign_number") or 0)
    out: list[dict[str, Any]] = []
    for r in ordered:
        hk = r.get("hotkey_full") or ""
        ck = hk_ck.get(hk) or "unknown"
        repo = r.get("hf_repo") or ""
        sc = wins_map.get(ck, 0) if ck != "unknown" else 0
        out.append(
            {
                "reign_number": r.get("reign_number"),
                "hf_name": hf_account(repo),
                "coldkey": ck,
                "success_count": sc,
                "winning_total_times": WINNER_TOP_SLOTS * sc,
            }
        )
    return out


def format_subnet_info(data: dict[str, Any]) -> list[tuple[str, str]]:
    """Flatten chain / market / stats for a summary table."""
    rows: list[tuple[str, str]] = []
    rows.append(("updated_at", str(data.get("updated_at", "—"))))
    ch = data.get("chain") or {}
    for k in ("name", "seed_repo"):
        if k in ch:
            rows.append((f"chain.{k}", str(ch[k])))
    m = data.get("market") or {}
    for k, v in sorted(m.items()):
        rows.append((f"market.{k}", str(v)))
    st = data.get("stats") or {}
    for k, v in sorted(st.items()):
        rows.append((f"stats.{k}", str(v)))
    return rows


def analyze_history(history: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(history)
    verdicts = Counter(h.get("verdict") for h in history)
    accepted = sum(1 for h in history if h.get("accepted"))
    by_hotkey_total: Counter[str] = Counter()
    by_hotkey_wins: Counter[str] = Counter()
    by_hotkey_mu: defaultdict[str, list[float]] = defaultdict(list)

    for h in history:
        hk = h.get("hotkey") or "unknown"
        by_hotkey_total[hk] += 1
        if h.get("accepted"):
            by_hotkey_wins[hk] += 1
        m = h.get("mu_hat")
        if isinstance(m, (int, float)) and m != 0:
            by_hotkey_mu[hk].append(float(m))

    hotkey_stats: list[dict[str, Any]] = []
    for hk, tot in by_hotkey_total.items():
        w = by_hotkey_wins[hk]
        mus = by_hotkey_mu.get(hk, [])
        hotkey_stats.append(
            {
                "hotkey": hk,
                "attempts": tot,
                "wins": w,
                "win_rate": w / tot if tot else 0.0,
                "avg_mu_hat": sum(mus) / len(mus) if mus else None,
            }
        )
    hotkey_stats.sort(key=lambda x: (x["wins"], x["win_rate"]), reverse=True)

    return {
        "n_evals": n,
        "verdicts": dict(verdicts),
        "accepted_count": accepted,
        "acceptance_rate": accepted / n if n else 0.0,
        "hotkey_stats": hotkey_stats,
    }


def html_report(data: dict[str, Any], source_url: str) -> str:
    updated = escape(str(data.get("updated_at", "")))
    king = data.get("king") or {}
    stats = data.get("stats") or {}
    market = data.get("market") or {}
    watchdog = data.get("watchdog") or {}
    history: list = data.get("history") or []
    score_window = data.get("score_window") or {}
    king_chain: list = data.get("king_chain") or []

    now = parse_ts(str(data.get("updated_at"))) or datetime.now(timezone.utc)
    reigns = reign_rows_from_king(king, now=now)
    hist_an = analyze_history(history)
    ck_overview = compute_coldkey_overview(data)
    reign_win_rows = compute_reign_winner_table(data, now)
    subnet_kv = format_subnet_info(data)

    # Summary cards
    acc_rate_pct = 100.0 * hist_an["acceptance_rate"]
    st_queued = stats.get("queued", "—")
    st_acc = stats.get("accepted", "—")
    st_rej = stats.get("rejected", "—")
    st_fail = stats.get("failed", "—")

    rows_king_chain = ""
    for row in king_chain[:12]:
        hk = escape(str(row.get("hotkey", ""))[:18] + "…")
        uid = escape(str(row.get("uid", "")))
        repo = escape(str(row.get("hf_repo", "")))
        w = row.get("weight")
        usd_h = row.get("usd_per_hour")
        alpha_h = row.get("alpha_per_hour")
        tao_h = row.get("tao_per_hour")
        rows_king_chain += (
            f"<tr><td>{hk}</td><td>{uid}</td><td class='mono'>{repo}</td>"
            f"<td>{w}</td><td>{_fmt_num(alpha_h)}</td><td>{_fmt_num(tao_h)}</td><td>${_fmt_num(usd_h)}</td></tr>"
        )

    rows_reigns = ""
    for r in reigns[:30]:
        dur = r.get("duration_hours")
        dur_s = f"{dur:.2f} h" if dur is not None else "—"
        rn = escape(str(r.get("reign_number", "")))
        hk = escape(str(r.get("hotkey_full", ""))[:24] + "…")
        repo = escape(str(r.get("hf_repo", "")))
        rows_reigns += (
            f"<tr><td>{rn}</td><td title='{escape(r.get('hotkey_full',''))}'>{hk}</td>"
            f"<td class='mono'>{repo}</td><td>{dur_s}</td>"
            f"<td>{escape(str(r.get('challenge_id','')))}</td></tr>"
        )

    rows_hotkey = ""
    for hs in hist_an["hotkey_stats"][:25]:
        hk = escape(hs["hotkey"][:20] + "…")
        wr = 100.0 * hs["win_rate"]
        mu = hs["avg_mu_hat"]
        mu_s = f"{mu:.4f}" if mu is not None else "—"
        rows_hotkey += (
            f"<tr><td title='{escape(hs['hotkey'])}'>{hk}</td><td>{hs['wins']}</td>"
            f"<td>{hs['attempts']}</td><td>{wr:.1f}%</td><td>{mu_s}</td></tr>"
        )

    verdict = hist_an["verdicts"]
    v_king = verdict.get("king", 0)
    v_chal = verdict.get("challenger", 0)
    v_err = verdict.get("error", 0)
    n_h = max(1, hist_an["n_evals"])
    pct = lambda x: min(100.0, 100.0 * x / n_h)
    pw_k, pw_c, pw_e = pct(v_king), pct(v_chal), pct(v_err)

    cur = reigns[0] if reigns else {}
    cur_dur = cur.get("duration_hours")
    kc0 = king_chain[0] if king_chain else {}
    usd_h = kc0.get("usd_per_hour")
    est_usd = (cur_dur or 0) * float(usd_h or 0) if usd_h is not None else None

    inv = compute_reign_incentives(data)
    wins_ck = count_accepted_wins_by_coldkey(history)

    rows_incentive_ck = ""
    for row in inv["by_coldkey"][:50]:
        ck_full = str(row["coldkey"])
        ck_disp = (
            escape(ck_full[:16] + "…") if len(ck_full) > 18 else escape(ck_full)
        )
        orgs = escape(", ".join(row["hf_orgs"][:6]))
        if len(row["hf_orgs"]) > 6:
            orgs += "…"
        rows_incentive_ck += (
            f"<tr><td class='mono' title='{escape(ck_full)}'>{ck_disp}</td>"
            f"<td>{orgs}</td><td>{row['reigns']}</td><td>{row['hours']:.2f}</td>"
            f"<td>${row['usd']:,.2f}</td><td>{row['alpha']:,.2f}</td><td>{row['tao']:.4f}</td></tr>"
        )

    rows_incentive_org = ""
    for row in inv["by_hf_org"][:40]:
        rows_incentive_org += (
            f"<tr><td>{escape(row['hf_org'])}</td><td>{row['hours']:.2f}</td>"
            f"<td>${row['usd']:,.2f}</td><td>{row['alpha']:,.2f}</td><td>{row['tao']:.4f}</td></tr>"
        )

    rows_incentive_detail = ""
    for row in inv["reign_details"][:28]:
        fb = "†" if row.get("rate_fallback") else ""
        hk_raw = str(row["hotkey"])
        hk_s = escape(hk_raw[:14] + "…") if len(hk_raw) > 16 else escape(hk_raw)
        ck_full = str(row["coldkey"])
        ck_vis = (
            escape(ck_full[:14] + "…") if len(ck_full) > 16 else escape(ck_full)
        )
        rows_incentive_detail += (
            f"<tr><td>{row.get('reign_number')}</td>"
            f"<td class='mono' title='{escape(str(row['hotkey']))}'>{hk_s}</td>"
            f"<td class='mono' title='{escape(ck_full)}'>{ck_vis}</td>"
            f"<td>{escape(row['hf_org'])}</td><td>{row['hours']:.2f}</td>"
            f"<td>${row['usd']:,.2f}</td><td>{fb}</td></tr>"
        )

    rows_wins_ck = ""
    for row in wins_ck[:30]:
        ck_s = escape(
            str(row["coldkey"])[:18] + "…"
            if len(str(row["coldkey"])) > 20
            else str(row["coldkey"])
        )
        rows_wins_ck += (
            f"<tr><td class='mono' title='{escape(str(row['coldkey']))}'>{ck_s}</td>"
            f"<td>{row['accepted_wins']}</td></tr>"
        )

    rows_ck_overview = ""
    for row in ck_overview[:80]:
        ck = str(row["coldkey"])
        ck_disp = escape(ck[:18] + "…") if len(ck) > 20 else escape(ck)
        rows_ck_overview += (
            f"<tr><td class='mono' title='{escape(ck)}'>{ck_disp}</td>"
            f"<td>{escape(row['hf_name'])}</td>"
            f"<td>{100.0 * row['success_rate']:.1f}%</td>"
            f"<td>{row['success_count']}</td><td>{row['submit_total']}</td>"
            f"<td>{row['winning_total_times']}</td></tr>"
        )

    rows_reign_win = ""
    for row in reign_win_rows:
        ck = str(row["coldkey"])
        ck_disp = escape(ck[:16] + "…") if len(ck) > 18 else escape(ck)
        rows_reign_win += (
            f"<tr><td>{row.get('reign_number')}</td>"
            f"<td>{escape(row['hf_name'])}</td>"
            f"<td class='mono' title='{escape(ck)}'>{ck_disp}</td>"
            f"<td>{row['success_count']}</td>"
            f"<td>{row['winning_total_times']}</td></tr>"
        )

    rows_subnet = ""
    for key, val in subnet_kv:
        rows_subnet += (
            f"<tr><td class='mono'>{escape(key)}</td>"
            f"<td class='mono'>{escape(val)}</td></tr>"
        )

    mean_usd = inv["mean_top5_usd_per_h"]

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>Teutonic SN3 dashboard — analysis</title>
  <style>
    :root {{
      --bg: #0f1419;
      --card: #1a2332;
      --muted: #8b9bb4;
      --text: #e7eef8;
      --accent: #3d8bfd;
      --ok: #3ecf8e;
      --warn: #f5a623;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; font-family: ui-sans-serif, system-ui, sans-serif;
      background: var(--bg); color: var(--text); line-height: 1.5;
      padding: 1.5rem; max-width: 1200px; margin-inline: auto;
    }}
    h1 {{ font-size: 1.35rem; font-weight: 600; margin: 0 0 0.5rem; }}
    h2 {{ font-size: 1rem; font-weight: 600; color: var(--muted); margin: 1.5rem 0 0.75rem;
      text-transform: uppercase; letter-spacing: 0.06em; }}
    .meta {{ color: var(--muted); font-size: 0.85rem; margin-bottom: 1.25rem; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 0.75rem; }}
    .card {{
      background: var(--card); border-radius: 10px; padding: 1rem 1.1rem;
      border: 1px solid rgba(255,255,255,0.06);
    }}
    .card strong {{ display: block; font-size: 1.4rem; font-weight: 600; color: var(--accent); }}
    .card span {{ font-size: 0.8rem; color: var(--muted); }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; }}
    th, td {{ text-align: left; padding: 0.45rem 0.5rem; border-bottom: 1px solid rgba(255,255,255,0.06); }}
    th {{ color: var(--muted); font-weight: 500; font-size: 0.75rem; text-transform: uppercase; }}
    .mono {{ font-family: ui-monospace, monospace; font-size: 0.82rem; word-break: break-all; }}
    .bar {{ display: flex; height: 10px; border-radius: 4px; overflow: hidden; margin: 0.5rem 0; }}
    .bar span {{ display: block; height: 100%; flex-shrink: 0; }}
    .b-king {{ background: #5c6bc0; }}
    .b-chal {{ background: var(--ok); }}
    .b-err {{ background: #e57373; }}
    .legend {{ font-size: 0.8rem; color: var(--muted); }}
    a {{ color: var(--accent); }}
  </style>
</head>
<body>
  <h1>Teutonic SN3 — evaluation analytics</h1>
  <p class="meta">Source: <a href="{escape(source_url)}">{escape(source_url)}</a><br/>
  Updated (payload): {updated}</p>

  <div class="grid">
    <div class="card"><strong>{escape(str(king.get('hf_repo','—')))}</strong><span>Current king HF repo</span></div>
    <div class="card"><strong>{escape(str(king.get('reign_number','—')))}</strong><span>Reign #</span></div>
    <div class="card"><strong>{_fmt_num(cur_dur)} h</strong><span>Current reign length (est.)</span></div>
    <div class="card"><strong>${_fmt_num(est_usd)}</strong><span>Est. USD this reign (usd/h × hours, from king_chain)</span></div>
    <div class="card"><strong>{acc_rate_pct:.1f}%</strong><span>Historical acceptance rate ({hist_an['accepted_count']}/{hist_an['n_evals']} evals)</span></div>
    <div class="card"><strong>{escape(str(market.get('tao_price_usd','—')))}</strong><span>TAO USD (market)</span></div>
  </div>

  <h2>Validator stats (pipeline)</h2>
  <div class="grid">
    <div class="card"><strong>{st_queued}</strong><span>Queued</span></div>
    <div class="card"><strong>{st_acc}</strong><span>Accepted</span></div>
    <div class="card"><strong>{st_rej}</strong><span>Rejected</span></div>
    <div class="card"><strong>{st_fail}</strong><span>Failed</span></div>
  </div>

  <h2>Watchdog</h2>
  <p class="meta">Phase: {escape(str(watchdog.get('phase','?')))} ·
  Challenge: {escape(str(watchdog.get('current_challenge_id','?')))}
  · Last tick: {escape(str(watchdog.get('last_tick_completed_at','')))}</p>

  <h2>Weight window (score_window)</h2>
  <p class="meta">{escape(str(score_window.get('window_id','')))} ·
  started {escape(str(score_window.get('started_at','')))}</p>

  <h2>Top weighted miners (king_chain)</h2>
  <table>
    <thead><tr><th>Hotkey</th><th>UID</th><th>HF repo</th><th>W</th><th>α / h</th><th>τ / h</th><th>USD / h</th></tr></thead>
    <tbody>{rows_king_chain}</tbody>
  </table>

  <h2>Coldkey leaderboard (full eval history)</h2>
  <p class="meta">From <code>history</code> only. <strong>Submit total</strong> = rows with a resolved coldkey (direct or via hotkey map). <strong>Success</strong> = <code>accepted=true</code>. <strong>Winning total times</strong> = {WINNER_TOP_SLOTS} × success count — scaling for the top-{WINNER_TOP_SLOTS} weight rotation (each crown counts as {WINNER_TOP_SLOTS} winner-window units; not on-chain emissions).</p>
  <table>
    <thead><tr><th>Coldkey</th><th>HF name (mode)</th><th>Success rate</th><th>Success #</th><th>Submit #</th><th>Winning total</th></tr></thead>
    <tbody>{rows_ck_overview}</tbody>
  </table>

  <h2>Monarch chain: reign × coldkey × lifetime winner score</h2>
  <p class="meta">Embedded <code>king → previous_king</code> chain, ascending reign #. <strong>Success #</strong> / <strong>Winning total</strong> use the same lifetime coldkey stats as above (not reset per reign).</p>
  <table>
    <thead><tr><th>Reign #</th><th>HF name</th><th>Coldkey</th><th>Success #</th><th>Winning total</th></tr></thead>
    <tbody>{rows_reign_win}</tbody>
  </table>

  <h2>Estimated emissions while king (by coldkey)</h2>
  <p class="meta">Each monarch reign × hourly rate from <strong>king_chain</strong> for that hotkey (same ≈USD/h for all five top slots in the snapshot). If a past king’s hotkey is not in today’s top-5, we use the mean top-5 rate (<strong>${mean_usd:,.2f}</strong> USD/h) — marked † in the detail table. Coldkeys come from <strong>king_chain</strong> + latest <strong>history</strong> match. HF namespace = first segment of <code>hf_repo</code>.</p>
  <table>
    <thead><tr><th>Coldkey</th><th>HF namespaces</th><th>Reigns</th><th>Hours</th><th>Est. USD</th><th>Est. α</th><th>Est. τ</th></tr></thead>
    <tbody>{rows_incentive_ck}</tbody>
  </table>

  <h2>Same estimate by Hugging Face account (namespace)</h2>
  <table>
    <thead><tr><th>HF account</th><th>Hours</th><th>Est. USD</th><th>Est. α</th><th>Est. τ</th></tr></thead>
    <tbody>{rows_incentive_org}</tbody>
  </table>

  <h2>Monarch reign detail (rate † = fallback)</h2>
  <table>
    <thead><tr><th>Reign</th><th>Hotkey</th><th>Coldkey</th><th>HF</th><th>h</th><th>USD</th><th>†</th></tr></thead>
    <tbody>{rows_incentive_detail}</tbody>
  </table>

  <h2>Successful on-chain challenges by coldkey (history)</h2>
  <p class="meta">Rows where <code>accepted=true</code> (won vs king at eval time).</p>
  <table>
    <thead><tr><th>Coldkey</th><th>Accepted wins</th></tr></thead>
    <tbody>{rows_wins_ck}</tbody>
  </table>

  <h2>Recent monarchs &amp; reign length</h2>
  <p class="meta">Durations: for past kings, time until the next crowning; for current king, until dashboard timestamp.</p>
  <table>
    <thead><tr><th>#</th><th>King</th><th>Repo</th><th>Reign</th><th>Challenge</th></tr></thead>
    <tbody>{rows_reigns}</tbody>
  </table>

  <h2>Evaluation history verdicts</h2>
  <div class="bar">
    <span class="b-king" style="width:{pw_k:.2f}%"></span>
    <span class="b-chal" style="width:{pw_c:.2f}%"></span>
    <span class="b-err" style="width:{pw_e:.2f}%"></span>
  </div>
  <p class="legend">King retained {v_king} · Challenger won {v_chal} · Error {v_err} (of {hist_an['n_evals']})</p>

  <h2>Miners by successful challenges (accepted)</h2>
  <table>
    <thead><tr><th>Hotkey</th><th>Wins</th><th>Attempts</th><th>Win rate</th><th>Avg μ̂</th></tr></thead>
    <tbody>{rows_hotkey}</tbody>
  </table>

  <h2>Subnet &amp; market snapshot</h2>
  <table>
    <thead><tr><th>Field</th><th>Value</th></tr></thead>
    <tbody>{rows_subnet}</tbody>
  </table>

  <footer class="meta" style="margin-top:2rem;">
    Generated by training/analyze.py · Not financial advice; emissions are estimates from dashboard JSON.
  </footer>
</body>
</html>
"""


def _fmt_num(x: Any) -> str:
    if x is None:
        return "—"
    try:
        if abs(float(x)) >= 1000:
            return f"{float(x):,.2f}"
        return f"{float(x):.4f}"
    except (TypeError, ValueError):
        return str(x)


def _fmt_cell(val: Any, width: int, *, default: str = "—") -> str:
    s = default if val is None else str(val)
    if width <= 0:
        return s
    return f"{s:<{width}}"[:width]


def _fmt_duration(seconds: float | None) -> str:
    if seconds is None:
        return "—"
    seconds = max(0.0, seconds)
    seconds = int(seconds)
    days = seconds // 86400
    seconds = seconds % 86400
    hours = seconds // 3600
    seconds = seconds % 3600
    minutes = seconds // 60
    seconds = seconds % 60
    return f"{days}d {hours:02d}h {minutes:02d}m {seconds:02d}s"


def text_report(data: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("Teutonic SN3 — dashboard analysis")
    lines.append("=" * 50)
    lines.append(f"updated_at: {data.get('updated_at')}")
    king = data.get("king") or {}
    lines.append(f"Current king: {king.get('hf_repo')}")
    lines.append(f"  hotkey: {king.get('hotkey')}")
    lines.append(f"  reign_number: {king.get('reign_number')}")
    now = parse_ts(str(data.get("updated_at"))) or datetime.now(timezone.utc)
    # for r in reign_rows_from_king(king, now=now)[:15]:
    #     d = r.get("duration_hours")
    #     ds = f"{d:.2f}h" if d is not None else "?"
    #     lines.append(f"  Reign #{r['reign_number']}: {ds} · {r.get('hf_repo')}")

    stats = data.get("stats") or {}
    lines.append("Pipeline stats: " + ", ".join(f"{k}={v}" for k, v in stats.items()))

    histories = data.get("history") or []
    challengers: list[dict[str, Any]] = []
    for history in histories:
        verdict = history.get("verdict")
        if verdict != "challenger":
            continue
        uid = history.get("uid")
        repo_raw = history.get("challenger_repo") or ""
        if "/" in repo_raw:
            parts = repo_raw.split("/", 2)
            repo = parts[0] + "/" + parts[1].split("Teutonic-LXXX-")[-1] if len(parts) >= 2 else repo_raw
        else:
            repo = repo_raw or "—"
        coldkey_raw = history.get("coldkey")
        if coldkey_raw and len(str(coldkey_raw)) > 8:
            coldkey = f"{coldkey_raw[:7]}"
        else:
            coldkey = coldkey_raw
        when = history.get("timestamp")
        challengers.append(
            {
                "uid": uid,
                "repo": repo,
                "coldkey": coldkey,
                "verdict": verdict,
                "when": when,
            }
        )

    # Newest-first. Top 5: duration = now − crowned_at. Rest: span of 5 crowns = t[i−5] − t[i].
    lines.append("")
    lines.append(
        "Challengers (newest first); duration: top 5 = now − timestamp, "
        "else = timestamp 5 rows above − this row:"
    )
    lines.append(
        f"{_fmt_cell('uid', 4)} | {_fmt_cell('repo', 30)} | {_fmt_cell('coldkey', 7)} | "
        f"{_fmt_cell('verdict', 10)} | {_fmt_cell('when', 20)} | {_fmt_cell('duration', 10)}"
    )
    duration_per_coldkey = {}
    hf_name_per_coldkey = {}
    for i, row in enumerate(challengers):
        t_cur = parse_ts(str(row["when"]) if row["when"] is not None else None)
        duration_s: float | None = None
        if i < 5:
            if t_cur:
                duration_s = (now - t_cur).total_seconds()
        elif t_cur:
            t_ref = parse_ts(
                str(challengers[i - 5]["when"]) if challengers[i - 5]["when"] is not None else None
            )
            if t_ref:
                duration_s = (t_ref - t_cur).total_seconds()
        if row["coldkey"] not in duration_per_coldkey:
            duration_per_coldkey[row["coldkey"]] = 0.0
        duration_per_coldkey[row["coldkey"]] += duration_s
        if row["coldkey"] not in hf_name_per_coldkey:
            hf_name_per_coldkey[row["coldkey"]] = hf_account(row["repo"])
        lines.append(
            f"{_fmt_cell(row['uid'], 4)} | {_fmt_cell(row['repo'], 30)} | {_fmt_cell(row['coldkey'], 7)} | "
            f"{_fmt_cell(row['verdict'], 10)} | {_fmt_cell(row['when'], 20)} | "
            f"{_fmt_cell(_fmt_duration(duration_s), 10)}"
        )

    for coldkey, duration in duration_per_coldkey.items():
        lines.append(f"Coldkey {coldkey} ({_fmt_cell(hf_name_per_coldkey[coldkey], 15)}): {_fmt_duration(duration)}")
    lines.append("")

    h = analyze_history(histories)
    lines.append(
        f"History: {h['n_evals']} evals, acceptance {h['acceptance_rate']*100:.1f}% "
        f"({h['accepted_count']} accepted)"
    )
    lines.append("Verdicts: " + ", ".join(f"{k}={v}" for k, v in sorted(h["verdicts"].items())))
    lines.append("Top miners by wins (accepted):")
    for hs in h["hotkey_stats"][:15]:
        lines.append(
            f"  {hs['wins']}/{hs['attempts']} ({100*hs['win_rate']:.1f}%) — {hs['hotkey']}"
        )

    m = data.get("market") or {}
    lines.append(
        "Market: "
        + f"TAO ${m.get('tao_price_usd')} · α {m.get('sn3_alpha_price_usd')} USD · "
        + f"α/block gross {m.get('sn3_alpha_per_block_gross')}"
    )

    lines.append("")
    lines.append(
        f"Coldkey leaderboard (history): winning_total = {WINNER_TOP_SLOTS} × success_count"
    )
    for row in compute_coldkey_overview(data)[:35]:
        lines.append(
            f"  {row['coldkey']} | HF:{row['hf_name']} | "
            f"{100 * row['success_rate']:.1f}% | success {row['success_count']} | "
            f"submit {row['submit_total']} | winning_total {row['winning_total_times']}"
        )
    lines.append("")
    lines.append("Monarch chain × coldkey (embedded reigns, ascending #):")
    for row in compute_reign_winner_table(data, now):
        lines.append(
            f"  reign {row['reign_number']} | {row['hf_name']} | {row['coldkey']} | "
            f"success_life {row['success_count']} | winning_total {row['winning_total_times']}"
        )
    lines.append("")
    lines.append("Subnet / chain / stats:")
    for k, v in format_subnet_info(data):
        lines.append(f"  {k}: {v}")

    inv = compute_reign_incentives(data)
    lines.append("")
    lines.append(
        "Estimated emissions while king (reign hours × USD/h from king_chain, else mean top-5 rate)"
    )
    lines.append(
        f"  Mean top-5 USD/h snapshot: ${inv['mean_top5_usd_per_h']:.2f} "
        f"(α/h {inv['mean_top5_alpha_per_h']:.4f}, τ/h {inv['mean_top5_tao_per_h']:.4f})"
    )
    for row in inv["by_coldkey"][:25]:
        orgs = ", ".join(row["hf_orgs"])
        lines.append(
            f"  {row['coldkey']} | {orgs} | reigns={row['reigns']} h={row['hours']:.2f} "
            f"| USD ${row['usd']:,.2f} | α {row['alpha']:,.2f} | τ {row['tao']:.4f}"
        )
    lines.append("")
    lines.append("By Hugging Face namespace (same reign estimates):")
    for row in inv["by_hf_org"][:20]:
        lines.append(
            f"  {row['hf_org']}: ${row['usd']:,.2f} USD, h={row['hours']:.2f}"
        )

    lines.append("")
    lines.append("Successful challenges (accepted) by coldkey:")
    for row in count_accepted_wins_by_coldkey(data.get("history") or [])[:20]:
        lines.append(f"  {row['coldkey']}: {row['accepted_wins']} wins")

    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Analyze Teutonic SN3 dashboard.json")
    ap.add_argument("--url", default=DEFAULT_URL, help="dashboard.json URL")
    ap.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("teutonic_dashboard_report.html"),
        help="Output file (.html or .txt by extension)",
    )
    ap.add_argument(
        "--format",
        choices=("auto", "html", "text"),
        default="auto",
        help="Report format (default: from output extension)",
    )
    ap.add_argument("--stdout", action="store_true", help="Print text report to stdout")
    args = ap.parse_args()

    try:
        data = fetch_dashboard(args.url)
    except urllib.error.URLError as e:
        print(f"Failed to fetch: {e}", file=sys.stderr)
        sys.exit(1)
    except json.JSONDecodeError as e:
        print(f"Invalid JSON: {e}", file=sys.stderr)
        sys.exit(1)


    fmt = args.format
    if fmt == "auto":
        fmt = "html" if str(args.output).lower().endswith(".html") else "text"

    if fmt == "html":
        content = html_report(data, args.url)
    else:
        content = text_report(data)

    args.output.write_text(content, encoding="utf-8")
    print(f"Wrote {args.output} ({len(content):,} bytes, {fmt})")

    if args.stdout:
        print()
        print(text_report(data))


if __name__ == "__main__":
    main()
