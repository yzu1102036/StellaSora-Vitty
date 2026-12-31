"""Read-only live tower run analyzer for StellaSora-Vita.

Parses structured JSONL telemetry (``logs/maa_run_*.jsonl``) and settlement records
(``logs/爬塔纪录日志.txt``) into concise stability, economy, and build-quality tables.

Usage:
    python scripts/analyze_live_runs.py
    python scripts/analyze_live_runs.py --last 5
    python scripts/analyze_live_runs.py --since 2026-12-27T22:50:00
    python scripts/analyze_live_runs.py --json
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any


_RE_RECORD_HEADER = re.compile(
    r"^\[(?P<ts>\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\]\s*第\s*(?P<idx>\d+)\s*条完整纪录\s*"
    r"\(早退\s*(?P<aborts>\d+)\s*次\)\s*\|\s*队伍:\s*(?P<team>[^|]+?)\s*\|\s*"
    r"Lv\.(?P<level>\d+)\s*\|\s*(?P<score>\d+)分\s*\|\s*总抓\s*(?P<grabs>\d+)\s*\((?P<role_grabs>[^)]+)\)"
)
_RE_NOTES_TOTAL = re.compile(r"【音符】\(共\s*(?P<notes>\d+)\s*枚\)")
_RE_CONCERTO_DB = re.compile(r"底表核对\((?P<lv>\d+)级\)")
_RE_POT_EDIT = re.compile(
    r"【潜能改档估算】目标缺(?P<gap>\d+)级，已确认供体可转(?P<donor>\d+)级，转后仍缺(?P<after_gap>\d+)级\s*\|\s*未开卡：(?P<unopened>.+)"
)
_RE_NOTE_EDIT = re.compile(r"协奏总级数\s*(?P<c0>\d+)→(?P<c1>\d+)")
_RE_EVAL = re.compile(
    r"战力指数\s*(?P<power>[\d.]+).*?预估改档后\s*Lv\.(?P<est_lv>\d+)\s*\((?P<est_score>\d+)分\)"
)
_RE_PLUS3 = re.compile(r"\+3已选=(?P<p3>\d+)次")

_RE_650_BET = re.compile(r"检测到 650 赌局事件，赌前金币=(\d+)")
_RE_650_WIN = re.compile(r"650赌局命中\(金币\s*(\d+)->(\d+)")
_RE_650_LOSS = re.compile(r"650赌局未中\(金币\s*(\d+)->(\d+)")
_RE_POT_REROLL = re.compile(r"选牌刷新实付=(\d+)币")
_RE_ENH_START = re.compile(r"执行商店强化：费用=(\d+)币，余额=(\d+)币")
_RE_ENH_END = re.compile(r"结束商店强化：当前费用=(-?\d+)币，余额=(\d+)币")
_RE_SHOP_SUMMARY = re.compile(
    r"本店结算\(第(?P<visit>\d+)店/(?P<stype>[^)]+)\)\s*\|\s*金币\s*(?P<cin>-?\d+)->(?P<cout>-?\d+)\s*\|\s*"
    r"刷新=(?P<ref>\d+)次\s*\|\s*末档强化=(?P<enh>-?\d+)币\s*\|\s*购入=\[(?P<bought>.*)\]"
)
_RE_20F_SWEEP = re.compile(r"20F强化结束仍余\s*(\d+)\s*币且货架有可买商品，折返货架")
_RE_UNCONFIRMED_POT = re.compile(r"潜能归属未确认\s*(\S+)")


@dataclass
class ShopVisitTelemetry:
    visit: int
    shop_type: str = ""
    coins_in: int = -1
    coins_out: int = -1
    refreshes: int = 0
    enh_end_cost: int = -1
    bought_raw: str = ""
    full_price_drinks_200: int = 0
    note15_expensive: int = 0


@dataclass
class EpisodeTelemetry:
    file_name: str
    policy: str
    episode_in_file: int
    resumed: bool = False
    start_ts_local: str = ""
    end_ts_local: str = ""
    duration_sec: float = 0.0
    completed_tower: bool = False
    saved_record: bool = False
    failed_reason: str = ""
    gamble_650: str = "unseen"  # "win" | "loss" | "triggered" | "unseen"
    gamble_650_detail: str = ""
    pot_rerolls: int = 0
    pot_reroll_coins: int = 0
    shop_refreshes_by_visit: dict[int, int] = field(default_factory=dict)
    shop_end_coins_by_visit: dict[int, int] = field(default_factory=dict)
    shops: dict[int, ShopVisitTelemetry] = field(default_factory=dict)
    f20_post_enhance_sweeps: int = 0
    empty_card_retries: int = 0
    legacy_zero_card_clicks: int = 0
    ocr_unconfirmed_pots: list[str] = field(default_factory=list)
    error_count: int = 0
    warning_count: int = 0


@dataclass
class SettlementRecord:
    ts: str
    team: str
    aborts: int
    level: int
    score: int
    grabs: int
    role_grabs: str
    notes_total: int = 0
    concerto_db: int = 0
    concerto_after_edit: int = 0
    core_gap: int = 0
    donor_lvs: int = 0
    gap_after_edit: int = 0
    unopened: str = "无"
    all_21_opened: bool = True
    power_index: float = 0.0
    est_level_after_edit: int = 0
    est_score_after_edit: int = 0
    plus3_picked: int = 0
    # Joined JSONL telemetry fields
    matched_file: str = ""
    duration_sec: float = 0.0
    gamble_650: str = ""
    f15_end_coins: int = -1
    f20_end_coins: int = -1
    mid_shop_refreshes: int = 0
    f20_shop_refreshes: int = 0
    f20_sweeps: int = 0
    empty_retries: int = 0
    errors: int = 0


def _parse_iso_to_local(ts_utc: str) -> datetime | None:
    if not ts_utc:
        return None
    try:
        return datetime.fromisoformat(ts_utc).astimezone()
    except ValueError:
        return None


def _extract_policy_from_filename(name: str) -> str:
    m = re.match(r"maa_run_\d{8}_\d{6}_(.+)\.jsonl$", name)
    return m.group(1) if m else "unknown"


def parse_maa_jsonl_file(path: Path) -> list[EpisodeTelemetry]:
    """Parse one ``maa_run_*.jsonl`` file into 1 or more episodes (supports ``--loop``)."""
    policy = _extract_policy_from_filename(path.name)
    raw_lines = [ln for ln in path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
    if not raw_lines:
        return []

    events: list[dict[str, Any]] = []
    for ln in raw_lines:
        try:
            events.append(json.loads(ln))
        except json.JSONDecodeError:
            continue
    if not events:
        return []

    episodes: list[EpisodeTelemetry] = []
    cur: EpisodeTelemetry | None = None
    cur_start_dt: datetime | None = None
    last_dt: datetime | None = None
    current_shop_visit = 0

    def _start_new_ep(dt: datetime | None, *, resumed: bool = False) -> EpisodeTelemetry:
        nonlocal cur, cur_start_dt, current_shop_visit
        if cur is not None and last_dt is not None and cur_start_dt is not None:
            cur.end_ts_local = last_dt.strftime("%Y-%m-%d %H:%M:%S")
            cur.duration_sec = max(0.0, (last_dt - cur_start_dt).total_seconds())
        ep = EpisodeTelemetry(
            file_name=path.name,
            policy=policy,
            episode_in_file=len(episodes) + 1,
            resumed=resumed,
            start_ts_local=dt.strftime("%Y-%m-%d %H:%M:%S") if dt else "",
        )
        episodes.append(ep)
        cur = ep
        cur_start_dt = dt
        current_shop_visit = 1 if resumed else 0
        return ep

    for ev in events:
        dt = _parse_iso_to_local(str(ev.get("ts_utc", "")))
        if dt is not None:
            last_dt = dt
        if cur is None:
            _start_new_ep(dt)
        assert cur is not None

        kind = ev.get("kind")
        node = str(ev.get("node", "") or "")
        if kind == "node":
            status = str(ev.get("status", "") or "")
            detail = ev.get("detail") or {}
            if node == "通用650_识别塔内续行" and status == "starting":
                cur.resumed = True
            elif node == "星塔_节点_进入商店_agent" and status == "starting":
                current_shop_visit += 1
            elif node == "星塔_节点_商店_点击刷新_agent" and status == "action_starting":
                v = max(1, current_shop_visit)
                cur.shop_refreshes_by_visit[v] = cur.shop_refreshes_by_visit.get(v, 0) + 1
            elif status == "failed" and detail.get("reason"):
                cur.failed_reason = f"{node}:{detail.get('reason')}"
            continue

        if kind != "log":
            continue

        lvl = str(ev.get("level", "") or "").lower()
        msg = str(ev.get("message", "") or "")

        # Detect start of subsequent episode inside --loop
        if "[通用650] 开局策略 |" in msg:
            if cur.completed_tower or cur.saved_record or cur.pot_rerolls > 0 or current_shop_visit > 0:
                _start_new_ep(dt, resumed=False)
                assert cur is not None
            else:
                current_shop_visit = 0

        if lvl == "error":
            cur.error_count += 1
        elif lvl == "warning":
            cur.warning_count += 1

        if "空卡帧 0->0" in msg or "残影/未就绪帧" in msg:
            cur.empty_card_retries += 1
        elif "同屏最优直接拿取： 0->0" in msg:
            cur.legacy_zero_card_clicks += 1

        m_unc = _RE_UNCONFIRMED_POT.search(msg)
        if m_unc:
            cur.ocr_unconfirmed_pots.append(m_unc.group(1))

        m_bet = _RE_650_BET.search(msg)
        if m_bet and cur.gamble_650 == "unseen":
            cur.gamble_650 = "triggered"
            cur.gamble_650_detail = f"bet@{m_bet.group(1)}"
        m_win = _RE_650_WIN.search(msg)
        if m_win:
            cur.gamble_650 = "win"
            cur.gamble_650_detail = f"{m_win.group(1)}->{m_win.group(2)}"
        m_loss = _RE_650_LOSS.search(msg)
        if m_loss:
            cur.gamble_650 = "loss"
            cur.gamble_650_detail = f"{m_loss.group(1)}->{m_loss.group(2)}"

        m_rr = _RE_POT_REROLL.search(msg)
        if m_rr:
            cur.pot_rerolls += 1
            cur.pot_reroll_coins += int(m_rr.group(1))

        m_es = _RE_ENH_START.search(msg)
        if m_es:
            v = max(1, current_shop_visit)
            # Fallback estimate of balance after paying enhance fee if enhancement exits early
            cur.shop_end_coins_by_visit[v] = max(0, int(m_es.group(2)) - int(m_es.group(1)))

        m_ee = _RE_ENH_END.search(msg)
        if m_ee:
            v = max(1, current_shop_visit)
            cur.shop_end_coins_by_visit[v] = int(m_ee.group(2))

        m_ss = _RE_SHOP_SUMMARY.search(msg)
        if m_ss:
            v = int(m_ss.group("visit"))
            current_shop_visit = v
            bought_str = m_ss.group("bought")
            full_200 = len(re.findall(r"潜能特饮x1\(2\d\d\)|potential_drinkx1\(2\d\d\)", bought_str))
            n15_exp = len(re.findall(r"x15\((?:320|400)\)", bought_str))
            st_tel = ShopVisitTelemetry(
                visit=v,
                shop_type=m_ss.group("stype"),
                coins_in=int(m_ss.group("cin")),
                coins_out=int(m_ss.group("cout")),
                refreshes=int(m_ss.group("ref")),
                enh_end_cost=int(m_ss.group("enh")),
                bought_raw=bought_str,
                full_price_drinks_200=full_200,
                note15_expensive=n15_exp,
            )
            cur.shops[v] = st_tel
            cur.shop_refreshes_by_visit[v] = st_tel.refreshes
            cur.shop_end_coins_by_visit[v] = st_tel.coins_out

        if _RE_20F_SWEEP.search(msg):
            cur.f20_post_enhance_sweeps += 1

        if "已保存第" in msg and "完整文字纪录" in msg:
            cur.saved_record = True
        if "tower_completed" in msg or "tower_run_completed" in msg or "爬塔已完成" in msg:
            cur.completed_tower = True

    if cur is not None and last_dt is not None and cur_start_dt is not None:
        cur.end_ts_local = last_dt.strftime("%Y-%m-%d %H:%M:%S")
        cur.duration_sec = max(0.0, (last_dt - cur_start_dt).total_seconds())

    return episodes


def merge_resumed_episodes(episodes: list[EpisodeTelemetry]) -> list[EpisodeTelemetry]:
    """Merge an interrupted episode and its immediate checkpoint-resumed continuation for record joining."""
    merged: list[EpisodeTelemetry] = []
    for ep in episodes:
        if (
            ep.resumed
            and merged
            and not merged[-1].completed_tower
            and not merged[-1].saved_record
        ):
            prev = merged[-1]
            prev.end_ts_local = ep.end_ts_local
            prev.duration_sec += ep.duration_sec
            prev.completed_tower = ep.completed_tower
            prev.saved_record = ep.saved_record
            prev.failed_reason = ep.failed_reason  # cleared if resumed run succeeded!
            if prev.gamble_650 == "unseen" and ep.gamble_650 != "unseen":
                prev.gamble_650 = ep.gamble_650
                prev.gamble_650_detail = ep.gamble_650_detail
            prev.pot_rerolls += ep.pot_rerolls
            prev.pot_reroll_coins += ep.pot_reroll_coins
            # Offset resumed shop visit counter if structured shop summary wasn't present
            base_v = max(prev.shop_end_coins_by_visit.keys(), default=1)
            for v, cnt in ep.shop_refreshes_by_visit.items():
                 real_v = v if v in ep.shops else (v + base_v - 1 if v >= 1 and base_v >= 1 else v)
                 prev.shop_refreshes_by_visit[real_v] = prev.shop_refreshes_by_visit.get(real_v, 0) + cnt
            for v, c_end in ep.shop_end_coins_by_visit.items():
                real_v = v if v in ep.shops else (v + base_v if base_v == 1 else v)
                prev.shop_end_coins_by_visit[real_v] = c_end
            prev.shops.update(ep.shops)
            prev.f20_post_enhance_sweeps += ep.f20_post_enhance_sweeps
            prev.empty_card_retries += ep.empty_card_retries
            prev.legacy_zero_card_clicks += ep.legacy_zero_card_clicks
            prev.ocr_unconfirmed_pots.extend(ep.ocr_unconfirmed_pots)
            prev.error_count += ep.error_count
            prev.warning_count += ep.warning_count
            prev.file_name = f"{prev.file_name}+{ep.file_name}"
        else:
            # Deep-enough copy via dataclass fields
            merged.append(
                EpisodeTelemetry(
                    file_name=ep.file_name,
                    policy=ep.policy,
                    episode_in_file=ep.episode_in_file,
                    resumed=ep.resumed,
                    start_ts_local=ep.start_ts_local,
                    end_ts_local=ep.end_ts_local,
                    duration_sec=ep.duration_sec,
                    completed_tower=ep.completed_tower,
                    saved_record=ep.saved_record,
                    failed_reason=ep.failed_reason,
                    gamble_650=ep.gamble_650,
                    gamble_650_detail=ep.gamble_650_detail,
                    pot_rerolls=ep.pot_rerolls,
                    pot_reroll_coins=ep.pot_reroll_coins,
                    shop_refreshes_by_visit=dict(ep.shop_refreshes_by_visit),
                    shop_end_coins_by_visit=dict(ep.shop_end_coins_by_visit),
                    shops=dict(ep.shops),
                    f20_post_enhance_sweeps=ep.f20_post_enhance_sweeps,
                    empty_card_retries=ep.empty_card_retries,
                    legacy_zero_card_clicks=ep.legacy_zero_card_clicks,
                    ocr_unconfirmed_pots=list(ep.ocr_unconfirmed_pots),
                    error_count=ep.error_count,
                    warning_count=ep.warning_count,
                )
            )
    return merged


def parse_record_log(path: Path) -> list[SettlementRecord]:
    """Parse ``logs/爬塔纪录日志.txt`` blocks into structured ``SettlementRecord`` items."""
    if not path.is_file():
        return []
    text = path.read_text(encoding="utf-8", errors="replace")
    records: list[SettlementRecord] = []
    cur: SettlementRecord | None = None

    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("===="):
            continue
        m_hdr = _RE_RECORD_HEADER.match(line)
        if m_hdr:
            if cur is not None:
                records.append(cur)
            cur = SettlementRecord(
                ts=m_hdr.group("ts"),
                team=m_hdr.group("team").strip(),
                aborts=int(m_hdr.group("aborts")),
                level=int(m_hdr.group("level")),
                score=int(m_hdr.group("score")),
                grabs=int(m_hdr.group("grabs")),
                role_grabs=m_hdr.group("role_grabs").strip(),
            )
            continue
        if cur is None:
            continue

        m_nt = _RE_NOTES_TOTAL.search(line)
        if m_nt:
            cur.notes_total = int(m_nt.group("notes"))
        m_cd = _RE_CONCERTO_DB.search(line)
        if m_cd:
            cur.concerto_db = int(m_cd.group("lv"))
        m_pe = _RE_POT_EDIT.search(line)
        if m_pe:
            cur.core_gap = int(m_pe.group("gap"))
            cur.donor_lvs = int(m_pe.group("donor"))
            cur.gap_after_edit = int(m_pe.group("after_gap"))
            cur.unopened = m_pe.group("unopened").strip()
            cur.all_21_opened = (cur.unopened in ("无", "無", "None", ""))
        m_ne = _RE_NOTE_EDIT.search(line)
        if m_ne:
            cur.concerto_after_edit = int(m_ne.group("c1"))
        m_ev = _RE_EVAL.search(line)
        if m_ev:
            cur.power_index = float(m_ev.group("power"))
            cur.est_level_after_edit = int(m_ev.group("est_lv"))
            cur.est_score_after_edit = int(m_ev.group("est_score"))
        m_p3 = _RE_PLUS3.search(line)
        if m_p3:
            cur.plus3_picked = int(m_p3.group("p3"))

    if cur is not None:
        records.append(cur)
    return records


def join_records_with_telemetry(
    records: list[SettlementRecord],
    merged_episodes: list[EpisodeTelemetry],
    *,
    max_skew_sec: float = 45.0,
) -> None:
    """Attach JSONL economy/stability telemetry to each settlement record by timestamp proximity."""
    ep_times: list[tuple[datetime, EpisodeTelemetry]] = []
    for ep in merged_episodes:
        if ep.end_ts_local:
            try:
                ep_times.append((datetime.strptime(ep.end_ts_local, "%Y-%m-%d %H:%M:%S"), ep))
            except ValueError:
                continue

    for rec in records:
        try:
            r_dt = datetime.strptime(rec.ts, "%Y-%m-%d %H:%M:%S")
        except ValueError:
            continue
        best_ep: EpisodeTelemetry | None = None
        best_diff = max_skew_sec + 1.0
        for e_dt, ep in ep_times:
            diff = abs((e_dt - r_dt).total_seconds())
            if diff <= max_skew_sec and diff < best_diff:
                best_diff = diff
                best_ep = ep
        if best_ep is None:
            continue
        rec.matched_file = best_ep.file_name
        rec.duration_sec = best_ep.duration_sec
        rec.gamble_650 = best_ep.gamble_650
        max_v = max(best_ep.shop_end_coins_by_visit.keys(), default=0)
        f20_v = 4 if 4 in best_ep.shop_end_coins_by_visit else max_v
        f15_v = 3 if 3 in best_ep.shop_end_coins_by_visit else (f20_v - 1 if f20_v > 1 else 0)
        rec.f15_end_coins = best_ep.shop_end_coins_by_visit.get(f15_v, -1)
        rec.f20_end_coins = best_ep.shop_end_coins_by_visit.get(f20_v, -1)
        rec.f20_shop_refreshes = best_ep.shop_refreshes_by_visit.get(4, 0)
        rec.mid_shop_refreshes = sum(cnt for v, cnt in best_ep.shop_refreshes_by_visit.items() if v < 4)
        rec.f20_sweeps = best_ep.f20_post_enhance_sweeps
        rec.empty_retries = best_ep.empty_card_retries
        rec.errors = best_ep.error_count


def analyze_logs_directory(
    logs_dir: Path,
    *,
    last_n: int = 0,
    since_ts: str = "",
) -> dict[str, Any]:
    jsonl_files = sorted(logs_dir.glob("maa_run_*.jsonl"))
    raw_episodes: list[EpisodeTelemetry] = []
    for jf in jsonl_files:
        raw_episodes.extend(parse_maa_jsonl_file(jf))

    if since_ts:
        raw_episodes = [ep for ep in raw_episodes if ep.start_ts_local >= since_ts]

    merged_eps = merge_resumed_episodes(raw_episodes)
    records = parse_record_log(logs_dir / "爬塔纪录日志.txt")
    if since_ts:
        records = [r for r in records if r.ts >= since_ts]

    join_records_with_telemetry(records, merged_eps)

    if last_n > 0:
        raw_episodes = raw_episodes[-last_n:]
        records = records[-last_n:]

    summary: dict[str, Any] = {}
    if records:
        grabs_list = [r.grabs for r in records]
        scores_list = [r.score for r in records]
        gaps_list = [r.core_gap for r in records]
        conc_list = [r.concerto_db for r in records]
        win_cnt = sum(1 for r in records if r.gamble_650 == "win")
        loss_cnt = sum(1 for r in records if r.gamble_650 == "loss")
        summary = {
            "completed_runs": len(records),
            "avg_grabs": round(statistics.mean(grabs_list), 2),
            "max_grabs": max(grabs_list),
            "min_grabs": min(grabs_list),
            "avg_score": round(statistics.mean(scores_list), 1),
            "max_score": max(scores_list),
            "rainbow_9000_rate": round(sum(1 for s in scores_list if s >= 9000) / len(records), 4),
            "all_21_open_rate": round(sum(1 for r in records if r.all_21_opened) / len(records), 4),
            "grad_78_rate": round(sum(1 for g in grabs_list if g >= 78) / len(records), 4),
            "avg_core_gap": round(statistics.mean(gaps_list), 2),
            "avg_concerto_db": round(statistics.mean(conc_list), 2),
            "gamble_650_wins": win_cnt,
            "gamble_650_losses": loss_cnt,
        }

    stability = {
        "total_jsonl_segments": len(raw_episodes),
        "completed_segments": sum(1 for e in raw_episodes if e.completed_tower),
        "failed_segments": sum(1 for e in raw_episodes if bool(e.failed_reason)),
        "total_empty_card_retries": sum(e.empty_card_retries for e in raw_episodes),
        "total_legacy_zero_card_clicks": sum(e.legacy_zero_card_clicks for e in raw_episodes),
        "total_errors": sum(e.error_count for e in raw_episodes),
        "total_warnings": sum(e.warning_count for e in raw_episodes),
        "ocr_unconfirmed_pots": [p for e in raw_episodes for p in e.ocr_unconfirmed_pots],
    }

    return {
        "summary": summary,
        "stability": stability,
        "records": [asdict(r) for r in records],
        "episodes": [asdict(e) for e in raw_episodes],
    }


def format_report(report: dict[str, Any]) -> str:
    lines: list[str] = []
    st = report["stability"]
    sm = report["summary"]
    eps = report["episodes"]
    recs = report["records"]

    lines.append("=" * 96)
    lines.append("StellaSora-Vita 实机运行复盘报告")
    lines.append("=" * 96)
    lines.append(
        f"[稳定性总览] JSONL片段={st['total_jsonl_segments']} | 完赛={st['completed_segments']} | "
        f"超时/失败={st['failed_segments']} | 空卡帧防呆重扫={st['total_empty_card_retries']} | "
        f"旧版0->0盲点={st['total_legacy_zero_card_clicks']} | ERROR={st['total_errors']} | WARN={st['total_warnings']}"
    )
    if st["ocr_unconfirmed_pots"]:
        lines.append(f"[OCR归属未确认词条] {st['ocr_unconfirmed_pots']}")

    if eps:
        lines.append("")
        lines.append("--- 1. JSONL 执行片段明细 (稳定性 & 商店经济) ---")
        lines.append(
            f"{'时间':<19} | {'策略':<9} | {'耗时':>6} | {'状态':<10} | {'650赌局':<12} | "
            f"{'店刷(中/20F)':<11} | {'末币(15F/20F)':<13} | {'扫尾':>4} | {'空帧/0->0':<9} | {'ERR/WRN':<7}"
        )
        lines.append("-" * 120)
        for e in eps:
            dur_s = f"{int(e['duration_sec']) // 60}m{int(e['duration_sec']) % 60:02d}s"
            status_s = "OK" if e["completed_tower"] else (e["failed_reason"][:10] or "INCOMPLETE")
            if e["resumed"]:
                status_s = f"{status_s}(续)"
            g_s = e["gamble_650"]
            if e["gamble_650_detail"]:
                g_s = f"{g_s}:{e['gamble_650_detail']}"
            ref_map = {int(k): int(v) for k, v in e["shop_refreshes_by_visit"].items()}
            mid_ref = sum(v for k, v in ref_map.items() if k < 4)
            f20_ref = ref_map.get(4, 0)
            end_map = {int(k): int(v) for k, v in e["shop_end_coins_by_visit"].items()}
            c15 = end_map.get(3, -1)
            c20 = end_map.get(4, -1)
            c_str = f"{c15 if c15 >= 0 else '-'}/{c20 if c20 >= 0 else '-'}"
            emp_s = f"{e['empty_card_retries']}/{e['legacy_zero_card_clicks']}"
            err_s = f"{e['error_count']}/{e['warning_count']}"
            lines.append(
                f"{e['start_ts_local']:<19} | {e['policy'][:9]:<9} | {dur_s:>6} | {status_s:<10} | {g_s[:12]:<12} | "
                f"{f'{mid_ref}/{f20_ref}':<11} | {c_str:<13} | {e['f20_post_enhance_sweeps']:>4} | "
                f"{emp_s:<9} | {err_s:<7}"
            )

    if recs:
        lines.append("")
        lines.append("--- 2. 完整结算纪录明细 (构筑 & 评分) ---")
        lines.append(
            f"{'结算时间':<19} | {'650':<4} | {'等级/评分':<12} | {'总抓(三角色)':<14} | "
            f"{'+3':>2} | {'缺级(改后)':<10} | {'未开卡':<10} | {'音符/协奏(改后)':<14} | {'15F/20F余币':<11} | {'改档预估':<12}"
        )
        lines.append("-" * 132)
        for r in recs:
            g_tag = {"win": "赢", "loss": "输", "unseen": "未遇", "triggered": "触发"}.get(r["gamble_650"], "-")
            lv_sc = f"Lv.{r['level']}/{r['score']}"
            gr_s = f"{r['grabs']}({r['role_grabs']})"
            gap_s = f"缺{r['core_gap']}(缺{r['gap_after_edit']})"
            conc_s = f"{r['notes_total']}枚/{r['concerto_db']}→{r['concerto_after_edit']}级"
            c15 = r["f15_end_coins"]
            c20 = r["f20_end_coins"]
            rem_c = f"{c15 if c15 >= 0 else '-'}/{c20 if c20 >= 0 else '-'}"
            est_s = f"Lv.{r['est_level_after_edit']}/{r['est_score_after_edit']}"
            lines.append(
                f"{r['ts']:<19} | {g_tag:<4} | {lv_sc:<12} | {gr_s:<14} | "
                f"{r['plus3_picked']:>2} | {gap_s:<10} | {r['unopened'][:10]:<10} | {conc_s:<14} | "
                f"{rem_c:<11} | {est_s:<12}"
            )

        lines.append("")
        lines.append(
            f"[构筑统计 (N={sm['completed_runs']}) ] "
            f"均抓={sm['avg_grabs']} (min={sm['min_grabs']}, max={sm['max_grabs']}) | "
            f"均分={sm['avg_score']} (max={sm['max_score']}) | "
            f"彩录(>=9000)={sm['rainbow_9000_rate']*100:.1f}% | "
            f"21牌全开={sm['all_21_open_rate']*100:.1f}% | "
            f"78+抓率={sm['grad_78_rate']*100:.1f}% | "
            f"均核心缺级={sm['avg_core_gap']} | 均底表协奏={sm['avg_concerto_db']}级 | "
            f"650胜负={sm['gamble_650_wins']}赢/{sm['gamble_650_losses']}输"
        )
    lines.append("=" * 96)
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze StellaSora-Vita live tower JSONL & record logs.")
    parser.add_argument(
        "--logs-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "logs",
        help="Path to logs directory (default: <repo>/logs)",
    )
    parser.add_argument("--last", type=int, default=0, help="Only show the most recent N episodes/records")
    parser.add_argument(
        "--since",
        type=str,
        default="",
        help="Only include runs starting at or after local timestamp 'YYYY-MM-DD HH:MM:SS'",
    )
    parser.add_argument("--json", action="store_true", help="Output raw JSON summary instead of formatted table")
    args = parser.parse_args()

    since_norm = args.since.replace("T", " ").strip()
    report = analyze_logs_directory(args.logs_dir, last_n=max(0, args.last), since_ts=since_norm)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(format_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
