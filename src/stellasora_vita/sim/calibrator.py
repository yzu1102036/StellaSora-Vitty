"""Real-game JSONL log calibrator and DISCREPANCY auditor.

Ingests live episode logs emitted by ``RunEpisodeLogger`` and compares empirical
real-game distributions against ``SimCalibrationConfig`` / SuperVita priors.
"""

from __future__ import annotations

import json
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class CalibrationAudit:
    episodes_parsed: int
    metrics: dict[str, float]
    discrepancies: list[str]


def audit_jsonl_logs(log_dir: Path | str, *, expected_shop_restock_cost: int = 100) -> CalibrationAudit:
    """Scan ``*.jsonl`` episode logs in ``log_dir`` and emit an empirical audit."""
    path = Path(log_dir)
    files = sorted(path.glob("*.jsonl")) if path.exists() else []
    final_scores: list[int] = []
    restock_deltas: list[int] = []
    discrepancies: list[str] = []

    for fp in files:
        with fp.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec: dict[str, Any] = json.loads(line)
                if rec.get("event") == "settlement" and isinstance(rec.get("build_score"), int):
                    final_scores.append(rec["build_score"])
                if rec.get("action") == "restock_shop" and isinstance(rec.get("observed_coin_delta"), int):
                    restock_deltas.append(rec["observed_coin_delta"])

    metrics: dict[str, float] = {}
    if final_scores:
        metrics["mean_final_score"] = statistics.fmean(final_scores)
        metrics["rainbow_9000_rate"] = sum(1 for s in final_scores if s >= 9000) / len(final_scores)
    if restock_deltas:
        mean_restock = statistics.fmean(restock_deltas)
        metrics["mean_restock_coin_delta"] = mean_restock
        if abs(abs(mean_restock) - expected_shop_restock_cost) > 1.0:
            discrepancies.append(
                f"DISCREPANCY: restock coin delta observed {mean_restock:.1f} vs expected -{expected_shop_restock_cost}"
            )

    return CalibrationAudit(
        episodes_parsed=len(files),
        metrics=metrics,
        discrepancies=discrepancies,
    )
