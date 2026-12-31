"""Structured JSONL episode logger for offline replay and WorldCalibrator ingestion."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from stellasora_vita.contracts import CanonicalRunState, PolicyDecision, TransitionStatus


class RunEpisodeLogger:
    """Writes one structured JSONL file per run into ``logs/``."""

    def __init__(self, log_dir: Path | str = "logs", *, mode: str = "dry_run") -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.path = self.log_dir / f"run_{ts}_{mode}.jsonl"

    def _write(self, record: dict[str, Any]) -> None:
        record["ts_utc"] = datetime.now(timezone.utc).isoformat()
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def log_decision(
        self,
        *,
        scene: str,
        state: CanonicalRunState,
        decision: PolicyDecision,
        transition: TransitionStatus | None = None,
        observed_coin_delta: int | None = None,
    ) -> None:
        top = decision.ranked[0] if decision.ranked else None
        self._write(
            {
                "event": "decision",
                "scene": scene,
                "floor": state.floor,
                "coins": state.coins.value if state.coins.is_known else None,
                "coins_prov": state.coins.provenance.value,
                "e_plus2_prob": round(state.enhance_belief.expected_plus2_prob(), 4),
                "policy": decision.policy_id,
                "action": decision.chosen.type.value,
                "slot": decision.chosen.slot_index,
                "reason": top.reason if top else "",
                "total_ev": round(top.total_ev, 4) if top else 0.0,
                "transition": transition.value if transition else None,
                "observed_coin_delta": observed_coin_delta,
            }
        )

    def log_settlement(self, *, build_rank: int | None, build_score: int | None, verdict: str) -> None:
        self._write(
            {
                "event": "settlement",
                "build_rank": build_rank,
                "build_score": build_score,
                "verdict": verdict,
            }
        )
