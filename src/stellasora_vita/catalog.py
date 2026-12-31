"""v2.3.0+calibration static data catalog (Single Source of Truth).

Data attribution:
- Packed in ``data/v2_3_0/`` from ``星塔爬塔_RL模拟器开发包_v2.3.0+calibration.zip``
  (StellaSoraData @ 1c6436d, ss-lua @ 016dd2e, Nebula @ bccdb91).
- Large monster tables are lazily loaded so CLI startup stays millisecond-fast.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from stellasora_vita.contracts import ConcertoGoal

COMMON_NOTE_IDS: tuple[int, ...] = (90011, 90012, 90013, 90014, 90015, 90016, 90017)
TOWER_GROUP_ELEMENT_NOTES: dict[int, tuple[int, int]] = {
    1: (90022, 90021),  # 组1: 光, 地
    2: (90018, 90020),  # 组2: 水, 风
    3: (90019, 90023),  # 组3: 火, 暗
}

NOTE_NAME_TO_ID: dict[str, int] = {
    "强攻": 90011,
    "强攻之音": 90011,
    "幸运": 90012,
    "幸运之音": 90012,
    "暴发": 90013,
    "暴发之音": 90013,
    "体力": 90014,
    "体力之音": 90014,
    "专注": 90015,
    "专注之音": 90015,
    "技巧": 90016,
    "技巧之音": 90016,
    "绝招": 90017,
    "绝招之音": 90017,
    "水": 90018,
    "水之音": 90018,
    "火": 90019,
    "火之音": 90019,
    "风": 90020,
    "风之音": 90020,
    "地": 90021,
    "地之音": 90021,
    "光": 90022,
    "光之音": 90022,
    "暗": 90023,
    "暗之音": 90023,
}

_RICH_TAG_RE = re.compile(r"<[^>]+>|##([^#]+)#\d+#")


def strip_rich_text(text: str | None) -> str:
    if not text:
        return ""
    cleaned = _RICH_TAG_RE.sub(lambda m: m.group(1) or "", text)
    return cleaned.replace("\u000b", " ").strip()


def default_data_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "data" / "v2_3_0"


@dataclass(frozen=True, slots=True)
class BuildRankTier:
    level: int
    min_grade: int
    rarity: int


class GameCatalog:
    """Read-only indexed view over v2.3.0 static JSON tables."""

    def __init__(self, data_dir: Path | str | None = None) -> None:
        self.data_dir = Path(data_dir) if data_dir is not None else default_data_dir()
        self._manifest: dict[str, int] = self._load_json("_manifest.json")
        self.meta: dict[str, Any] = self._load_json("meta.json")
        self.config: dict[str, Any] = self._load_json("config.json")
        self.enums: dict[str, dict[str, int]] = self._load_json("enums.json")

        self.characters: dict[int, dict[str, Any]] = {
            int(row["Id"]): row for row in self._load_json("characters.json")
        }
        self.char_by_name: dict[str, int] = {
            str(row.get("Name", "")).strip(): int(row["Id"])
            for row in self.characters.values()
            if row.get("Name")
        }

        self.potentials: dict[int, dict[str, Any]] = {
            int(row["Id"]): row for row in self._load_json("potentials.json")
        }
        self.potential_by_name: dict[str, list[int]] = {}
        for pid, row in self.potentials.items():
            name = strip_rich_text(row.get("Name") or row.get("BriefDesc") or "")
            if name:
                self.potential_by_name.setdefault(name, []).append(pid)

        self.char_potentials: dict[int, dict[str, Any]] = {
            int(row["Id"]): row for row in self._load_json("char_potentials.json")
        }
        self.sub_note_skills: dict[int, dict[str, Any]] = {
            int(row["Id"]): row for row in self._load_json("sub_note_skills.json")
        }
        self.discs: dict[int, dict[str, Any]] = {
            int(row["Id"]): row for row in self._load_json("discs.json")
        }
        self.secondary_skills_by_group: dict[int, list[dict[str, Any]]] = {}
        for row in self._load_json("secondary_skills.json"):
            gid = row.get("GroupId")
            if gid is not None:
                self.secondary_skills_by_group.setdefault(int(gid), []).append(row)
        for rows in self.secondary_skills_by_group.values():
            rows.sort(key=lambda r: int(r.get("Level", 0)))

        self.events: dict[int, dict[str, Any]] = {
            int(row["Id"]): row for row in self._load_json("events.json")
        }
        self.event_options: dict[int, dict[str, Any]] = {}
        self.option_to_event: dict[int, int] = {}
        for eid, ev in self.events.items():
            for opt in ev.get("Options", []):
                oid = int(opt["Id"])
                self.event_options[oid] = opt
                self.option_to_event[oid] = eid

        raw_ranks = self._load_json("build_rank.json")
        self.build_ranks: tuple[BuildRankTier, ...] = tuple(
            sorted(
                (
                    BuildRankTier(
                        level=int(r["Level"]),
                        min_grade=int(r.get("MinGrade", 0)),
                        rarity=int(r.get("Rarity", 5)),
                    )
                    for r in raw_ranks
                ),
                key=lambda t: t.level,
            )
        )

    def _load_json(self, filename: str) -> Any:
        path = self.data_dir / filename
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh)

    def verify_manifest(self) -> dict[str, tuple[int, int]]:
        """Validate all 30 manifest table row counts; returns mismatches (empty = OK)."""
        mismatches: dict[str, tuple[int, int]] = {}
        for table_name, expected_count in self._manifest.items():
            data = self._load_json(f"{table_name}.json")
            actual = len(data)
            if actual != expected_count:
                mismatches[table_name] = (expected_count, actual)
        return mismatches

    def score_to_build_rank(self, score: int) -> int:
        """Convert BuildScore into BuildRank level 1..40 (L31=9000, L36=10650, L40=12000)."""
        level = 1
        for tier in self.build_ranks:
            if score >= tier.min_grade:
                level = tier.level
            else:
                break
        return level

    def rank_threshold(self, level: int) -> int:
        for tier in self.build_ranks:
            if tier.level == level:
                return tier.min_grade
        return 0

    def hud_note_ids_for_group(self, tower_group: int) -> tuple[int, ...]:
        e1, e2 = TOWER_GROUP_ELEMENT_NOTES.get(tower_group, (90022, 90021))
        return COMMON_NOTE_IDS + (e1, e2)

    def build_concerto_goals(
        self,
        main_disc_ids: tuple[int, ...] | list[int],
        current_notes: dict[int, int] | None = None,
    ) -> tuple[ConcertoGoal, ...]:
        """SPEC §4.3: Extract active concerto groups from main-slot discs (slots 0..2)."""
        notes = current_notes or {}
        goals: list[ConcertoGoal] = []
        for did in main_disc_ids[:3]:
            disc = self.discs.get(int(did))
            if not disc:
                continue
            for key in ("SecondarySkillGroupId1", "SecondarySkillGroupId2"):
                gid = int(disc.get(key) or 0)
                if gid <= 0:
                    continue
                rows = self.secondary_skills_by_group.get(gid, [])
                if not rows:
                    continue
                thresholds: list[dict[int, int]] = []
                cur_lvl = 0
                for row in rows:
                    raw_req = row.get("NeedSubNoteSkills") or {}
                    req = {int(k): int(v) for k, v in raw_req.items()}
                    thresholds.append(req)
                    if req and all(notes.get(nid, 0) >= cnt for nid, cnt in req.items()):
                        cur_lvl = int(row.get("Level", cur_lvl))
                goals.append(
                    ConcertoGoal(
                        group_id=gid,
                        current_level=cur_lvl,
                        thresholds_by_level=tuple(thresholds),
                    )
                )
        return tuple(goals)

    @staticmethod
    def recompute_concerto_level(goal: ConcertoGoal, notes: dict[int, int]) -> int:
        lvl = 0
        for idx, req in enumerate(goal.thresholds_by_level, start=1):
            if req and all(notes.get(nid, 0) >= cnt for nid, cnt in req.items()):
                lvl = idx
        return lvl
