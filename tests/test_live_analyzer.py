"""Unit tests for scripts/analyze_live_runs.py."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path


def _load_analyzer_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "analyze_live_runs.py"
    spec = importlib.util.spec_from_file_location("analyze_live_runs", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["analyze_live_runs"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_live_analyzer_parses_loop_jsonl_and_record_txt(tmp_path: Path) -> None:
    mod = _load_analyzer_module()

    jsonl_path = tmp_path / "maa_run_20261227_230000_valuenet.jsonl"
    events = [
        {"ts_utc": "2026-12-27T15:00:00+00:00", "kind": "log", "level": "info", "message": "[通用650] 开局策略 | 协奏保底=开启"},
        {"ts_utc": "2026-12-27T15:00:20+00:00", "kind": "log", "level": "info", "message": "[通用650] 检测到 650 赌局事件，赌前金币=500，执行下注！"},
        {"ts_utc": "2026-12-27T15:00:25+00:00", "kind": "log", "level": "info", "message": "[通用650] 选牌界面复核确认 650赌局命中(金币 500->1230, +730)，继续爬塔！"},
        {"ts_utc": "2026-12-27T15:03:00+00:00", "kind": "log", "level": "warning", "message": "[通用650] 检测到选牌画面未渲染完成(空卡帧 0->0)，放弃本帧盲点等待重扫"},
        {"ts_utc": "2026-12-27T15:05:00+00:00", "kind": "log", "level": "info", "message": "[通用650] 本店结算(第3店/regular) | 金币 2100->1520 | 刷新=0次 | 末档强化=260币 | 购入=[潜能特饮x1(100), 潜能特饮x1(200)]"},
        {"ts_utc": "2026-12-27T15:07:00+00:00", "kind": "log", "level": "info", "message": "[通用650] 20F强化结束仍余 95 币且货架有可买商品，折返货架花光余钱再离塔"},
        {"ts_utc": "2026-12-27T15:07:10+00:00", "kind": "log", "level": "info", "message": "[通用650] 本店结算(第4店/final) | 金币 1680->5 | 刷新=2次 | 末档强化=-1币 | 购入=[潜能特饮x1(100), 风之音x5(90)]"},
        {"ts_utc": "2026-12-27T15:07:20+00:00", "kind": "log", "level": "info", "message": "[通用650] 已保存第 1 条完整文字纪录 -> x"},
        {"ts_utc": "2026-12-27T15:07:22+00:00", "kind": "log", "level": "info", "message": "$agent.custom.action.climb_tower_loop.run.tower_completed"},
    ]
    jsonl_path.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in events) + "\n", encoding="utf-8")

    # Convert end timestamp to local string so record matching works across timezones
    end_local = mod._parse_iso_to_local("2026-12-27T15:07:20+00:00").strftime("%Y-%m-%d %H:%M:%S")
    rec_txt = f"""========================================================================
[{end_local}] 第 1 条完整纪录 (早退 0 次) | 队伍: 小禾（圣夜）+埃莉诺+杏子 (风) | Lv.34 | 10305分 | 总抓 79 (34/23/22)
【音符】(共 245 枚)
【协奏】
  底表核对(13级): 流淌于梦的清风 Lv.4
【潜能改档估算】目标缺4级，已确认供体可转2级，转后仍缺2级 | 未开卡：无
【音符改档估算】按已读库存，协奏总级数 13→17，搬运10/15枚
【冲顶评估】战力指数 114.50 | 改档后核心缺 2 级 | 保留次选 0 级 | 预估改档后 Lv.37 (11200分)
【策略诊断】+3已选=10次
========================================================================
"""
    (tmp_path / "爬塔纪录日志.txt").write_text(rec_txt, encoding="utf-8")

    rep = mod.analyze_logs_directory(tmp_path)
    assert rep["stability"]["completed_segments"] == 1
    assert rep["stability"]["total_empty_card_retries"] == 1
    assert rep["summary"]["completed_runs"] == 1
    assert rep["summary"]["avg_grabs"] == 79.0
    assert rep["summary"]["all_21_open_rate"] == 1.0
    r0 = rep["records"][0]
    assert r0["gamble_650"] == "win"
    assert r0["f15_end_coins"] == 1520
    assert r0["f20_end_coins"] == 5
    assert r0["f20_shop_refreshes"] == 2
    assert r0["f20_sweeps"] == 1
    rendered = mod.format_report(rep)
    assert "Lv.34/10305" in rendered
