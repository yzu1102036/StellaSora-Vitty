"""任务入口准备、自动切属性塔、编队 1~6 自动切队与开打前秘纹直读。"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

from maa.agent.agent_server import AgentServer
from maa.context import Context
from maa.custom_action import CustomAction

from custom.climb_tower.climb_tower_potential.state import State
from custom.climb_tower.climb_tower_preparation import AscensionPreparation

from . import get_u650_logger
from .discs import _discover_concertos_from_setup_image
from .preset import (
    ELEMENT_TO_TOWER,
    _normalize_lang,
    build_priority_list_from_decoded,
    decode_share_code,
    parse_forbidden_list,
)
from .progress import NOTE_WEIGHT_PROFILES, _initial_effective_note_tier
from .screen import _ocr_region, capture, click_box_center
from .state import (
    FAST_POTENTIAL_PIPELINE_OVERRIDES,
    PARTY_DOT_CENTERS,
    PARTY_LEFT_ARROW,
    PARTY_RIGHT_ARROW,
    PARTY_TITLE_ROI,
    U650_DEFAULT_LOG_PATH,
    U650_SHOP_ABORT_NODE,
    Universal650State,
    _lang_ocr,
)

logger = get_u650_logger()

@AgentServer.custom_action("u650_prep")
class Universal650PreparationAction(CustomAction):
    """解码用户输入的潜能预设码，动态注入 priority_list、事件规则与主控对应属性塔."""

    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        node_data = context.get_node_data(argv.node_name) or {}
        attach = node_data.get("attach", {})
        share_code = str(attach.get("preset_share_code", "") or "").strip()
        forbidden = parse_forbidden_list(str(attach.get("forbidden_potentials", "") or ""))
        if not share_code:
            logger.error("[自动毕业爬塔] 请先在任务选项「潜能预设码」中粘贴游戏内导出的预设码后再启动。")
            context.tasker.post_stop()
            return False

        # 自动识别当前资源区服（原生台/国际/日/韩资源包会在对话/商店节点注入 lang_type/lang）
        ev_node_data = context.get_node_data("星塔_节点_进行对话选择_agent") or {}
        shop_node_data = context.get_node_data("星塔_节点_商店_商店主流程_agent") or {}
        lang = _normalize_lang(
            ev_node_data.get("attach", {}).get("lang_type")
            or shop_node_data.get("attach", {}).get("lang")
            or attach.get("lang")
            or "cn"
        )

        awei_non_edit_mode = bool(attach.get("awei_non_edit_mode", False))
        enable_877_active_block = bool(attach.get("enable_877_active_block", False))
        enable_f5_opening_abort = bool(attach.get("enable_f5_opening_abort", False))
        f5_min_effective_grabs = int(attach.get("f5_min_effective_grabs", 5))
        valuenet_weights_path = str(attach.get("valuenet_weights_path", "") or "").strip()

        try:
            decoded = decode_share_code(
                share_code,
                lang=lang,
                treat_all_lv1_as_must=awei_non_edit_mode,
            )
            priority_list = build_priority_list_from_decoded(decoded, forbidden=forbidden)
        except Exception as exc:
            logger.error(f"[通用650] 预设码解析失败，任务中止: {exc}")
            context.tasker.post_stop()
            return False

        err = AscensionPreparation._validate_priority_list(priority_list)
        if err:
            logger.error(f"[通用650] 生成的潜能优先级列表校验失败: {err}")
            context.tasker.post_stop()
            return False

        enable_650_abort = bool(attach.get("enable_650_abort", True))
        enable_12f_abort = bool(attach.get("enable_12f_abort", True))
        god_roll_mode = bool(attach.get("god_roll_mode", True))
        f12_min_core_grabs = int(attach.get("f12_min_core_grabs", 20))
        f12_min_coins = int(attach.get("f12_min_coins", 1600))
        f12_min_core_notes = int(attach.get("f12_min_core_notes", 60))
        f12_max_junk_cards = int(attach.get("f12_max_junk_cards", 1))
        f12_skew_max_note_sum = int(attach.get("f12_skew_max_note_sum", 90))
        f12_skew_min_single_note = int(attach.get("f12_skew_min_single_note", 5))
        f12_min_progress_ratio = float(attach.get("f12_min_progress_ratio", 0.34))
        if god_roll_mode:
            f12_min_core_grabs = max(f12_min_core_grabs, 28)
            f12_min_coins = max(f12_min_coins, 2200)
            f12_min_core_notes = max(f12_min_core_notes, 85)
            f12_max_junk_cards = 0
            f12_skew_max_note_sum = max(f12_skew_max_note_sum, 100)
        f19_refresh_min_net_coins = int(attach.get("f19_refresh_min_net_coins", 1550))
        f19_max_refreshes = int(attach.get("f19_max_refreshes", 1))
        target_party = int(attach.get("target_party", 0))
        enable_telemetry_upload = bool(attach.get("enable_telemetry_upload", False))
        telemetry_endpoint = attach.get("telemetry_endpoint")
        log_path = str(attach.get("record_log_path", U650_DEFAULT_LOG_PATH) or U650_DEFAULT_LOG_PATH)
        enable_auto_decompose = bool(attach.get("enable_auto_decompose", False))
        try:
            keep_top_k = max(2, min(15, int(attach.get("keep_top_k", 5))))
        except (TypeError, ValueError):
            keep_top_k = 5
        enable_auto_favorite = bool(attach.get("enable_auto_favorite", False))
        enable_auto_unlock_ordinary = bool(attach.get("enable_auto_unlock_ordinary", False))

        Universal650State.reset_session(
            decoded_preset=decoded,
            forbidden_names=forbidden,
            enable_650_abort=enable_650_abort,
            enable_12f_abort=enable_12f_abort,
            god_roll_mode=god_roll_mode,
            target_party=target_party,
            enable_telemetry_upload=enable_telemetry_upload,
            telemetry_endpoint=telemetry_endpoint,
            log_file_path=log_path,
            f12_min_core_grabs=f12_min_core_grabs,
            f12_min_coins=f12_min_coins,
            f12_min_core_notes=f12_min_core_notes,
            f12_max_junk_cards=f12_max_junk_cards,
            f12_skew_max_note_sum=f12_skew_max_note_sum,
            f12_skew_min_single_note=f12_skew_min_single_note,
            f12_min_progress_ratio=f12_min_progress_ratio,
            f19_refresh_min_net_coins=f19_refresh_min_net_coins,
            f19_max_refreshes=f19_max_refreshes,
            enable_harmony_floor=True,
            harmony_floor_lv2_groups=(
                attach["harmony_floor_lv2_groups"]
                if type(attach.get("harmony_floor_lv2_groups")) is int else 3
            ),
            enable_donor_stop_loss=(not awei_non_edit_mode),
            donor_stop_loss_after_f12=(not awei_non_edit_mode),
            donor_effective_cap=(not awei_non_edit_mode),
            enable_ceiling_core=bool(attach.get("enable_ceiling_core", True)),
            harmony_overrides=attach.get("harmony_overrides"),
            enable_auto_decompose=enable_auto_decompose,
            keep_top_k=keep_top_k,
            enable_auto_favorite=enable_auto_favorite,
            enable_auto_unlock_ordinary=enable_auto_unlock_ordinary,
            awei_non_edit_mode=awei_non_edit_mode,
            enable_877_active_block=enable_877_active_block,
            enable_f5_opening_abort=enable_f5_opening_abort,
            f5_min_effective_grabs=f5_min_effective_grabs,
            valuenet_weights_path=valuenet_weights_path,
        )
        if awei_non_edit_mode:
            Universal650State.optional_total_level_cap = 0

        Universal650State.generated_priority_list = list(priority_list)

        # 加载事件规则（默认跟随当前区服自动选用对应官方语言规则包，缺失时安全回退 CN）
        cfg_dir = Path(__file__).resolve().parents[3] / "agent_config"
        event_rules_file = str(attach.get("event_rules", "ascension_event_universal650_cn.json"))
        if lang != "cn" and event_rules_file in (
            "ascension_event_universal650_cn.json",
            "ascension_event_universal650_cn",
        ):
            localized_file = f"ascension_event_universal650_{lang}.json"
            if (cfg_dir / localized_file).exists():
                event_rules_file = localized_file
        event_path = (cfg_dir / event_rules_file).with_suffix(".json")
        event_rules = AscensionPreparation._load_event_rules(event_path)
        if not event_rules:
            logger.error(f"[通用650] 事件规则加载失败: {event_path}")
            return False

        # 注意：必须先合并 FAST_POTENTIAL_PIPELINE_OVERRIDES 再往「星塔_节点_选择潜能_agent」写入 attach，
        # 绝不能用 overrides.update(FAST_POTENTIAL_PIPELINE_OVERRIDES) 浅覆盖把 priority_list 冲掉！
        overrides: dict[str, Any] = {k: dict(v) for k, v in FAST_POTENTIAL_PIPELINE_OVERRIDES.items()}
        overrides[U650_SHOP_ABORT_NODE] = {"enabled": False}
        overrides["星塔_记录界面_读取数值_agent"] = {"next": ["星塔_保存记录_agent"]}
        pot_node_override = dict(overrides.get("星塔_节点_选择潜能_agent") or {})
        pot_node_override["attach"] = {
            "priority_list": priority_list,
            "max_refresh_count": Universal650State.max_refresh_general,
            "reserved_coin": 0 if Universal650State.enable_ceiling_core else 180,
        }
        overrides["星塔_节点_选择潜能_agent"] = pot_node_override
        overrides["星塔_节点_进行对话选择_agent"] = {
            "attach": {
                "rules": event_rules,
                "lang_type": lang,
            }
        }
        if lang == "kr":
            # 保留韩服原生「星塔_韩服_开启自动前进_agent」跳回节点，防止任务级 pipeline_override 覆盖丢失
            flow_node = context.get_node_data("星塔_爬塔流程_agent") or {}
            flow_next = list(
                flow_node.get("next")
                or [
                    "[JumpBack]星塔_点击空白处关闭_agent",
                    "通用650_检测早退",
                    "星塔_节点_进入商店_agent",
                    "[JumpBack]星塔_节点_进入潜能选择_agent",
                    "[JumpBack]星塔_节点_进入对话_agent",
                ]
            )
            if "[JumpBack]星塔_韩服_开启自动前进_agent" not in flow_next:
                flow_next.append("[JumpBack]星塔_韩服_开启自动前进_agent")
            overrides["星塔_爬塔流程_agent"] = {"next": flow_next}

        # 按主控属性自动切换属性塔
        tower_info = ELEMENT_TO_TOWER.get(decoded["element"])
        if tower_info:
            tpl, active_mels = tower_info
            overrides["星塔_属性塔选择_agent"] = {
                "recognition": {"param": {"template": [tpl]}},
                "attach": {"active_melodies": active_mels},
            }

        context.override_pipeline(overrides)
        if attach.get("reset_state", True):
            State.reset()

        # 断点续行：检测「开始位置=进入星塔后」或存在同预设未完成对局快照
        skip_node = context.get_node_data("星塔_跳过进入星塔流程_agent") or {}
        is_mid_tower_start = bool(skip_node.get("enabled", False))
        enable_checkpoint = bool(attach.get("enable_checkpoint_resume", True))
        restored_cp = enable_checkpoint and Universal650State.try_restore_checkpoint()
        # 入口原生兜底会持续返回主页。有效快照存在时，优先识别塔内续行或主页；若停留在星塔探索等外层界面则仅点击顶栏主页图标返回。
        if restored_cp and not is_mid_tower_start:
            context.override_pipeline({
                argv.node_name: {
                    "next": ["通用650_识别塔内续行", "星塔_出发_agent", "[JumpBack]通用_返回主页按钮"],
                    "timeout": 10000,
                },
            })
        if restored_cp or is_mid_tower_start:
            start_node = context.get_node_data("星塔_开始爬塔_agent") or {}
            start_next = start_node.get("next")
            potential_route = "[JumpBack]星塔_节点_进入潜能选择_agent"
            if isinstance(start_next, list) and potential_route not in start_next:
                context.override_pipeline({
                    "星塔_开始爬塔_agent": {"next": [potential_route, *start_next]},
                })
        if restored_cp:
            g_str = (
                "已中" if Universal650State.gamble_650_won
                else ("未中" if Universal650State.gamble_650_resolved else ("待判" if Universal650State.gamble_650_triggered else "未遇"))
            )
            if is_mid_tower_start:
                logger.info(
                    f"[自动毕业爬塔] 断点续行已恢复本局状态 | 商店={Universal650State.shop_visits}次 | "
                    f"650={g_str} | 已持潜能={len(State.owned_potentials)}张 | "
                    f"+3已选={Universal650State.new_plus3_count}次 | 强化+2={Universal650State.enhance_plus2_count}/5"
                )
            else:
                logger.info(
                    f"[自动毕业爬塔] 检测到未完成对局快照（商店={Universal650State.shop_visits}次, "
                    f"已持潜能={len(State.owned_potentials)}张），若继续塔内对局将自动续行，若全新开局将自动重置"
                )
        elif is_mid_tower_start:
            Universal650State.resumed_without_checkpoint = True
            Universal650State.potentials_reliable = False
            Universal650State.plus3_count_reliable = False
            Universal650State.effective_note_tier = _initial_effective_note_tier(Universal650State.base_note_tier)
            Universal650State.effective_note_tier_reason = "cold_start"
            logger.info("[自动毕业爬塔] 从星塔内冷启动续行（无匹配断点快照）：已自动关闭误判早退，潜能状态标记为未完整校验，首次进店将同步音符与楼层阶段")
        if is_mid_tower_start or restored_cp:
            logger.info(f"[通用650] 续行策略 | {Universal650State.experiment_settings_text()}")

        team_desc = " / ".join(
            f"{t['name']}(Lv6核{len(t['lv6_cores'])}"
            + (f",必抓1级{len(t.get('lv1_must_have', []))}" if t.get("lv1_must_have") else "")
            + f",替补{len(t['optionals'])})"
            for t in decoded["trekkers"]
        )
        eff_prof = NOTE_WEIGHT_PROFILES.get(Universal650State.effective_note_tier, NOTE_WEIGHT_PROFILES[2])
        hc_tag = (
            f"完整偏主控{Universal650State.hypercarry_shape}" if Universal650State.hypercarry_full_mode
            else (f"轻度偏主控{Universal650State.hypercarry_shape}" if Universal650State.hypercarry_light_mode else "常规")
        )
        logger.info(
            f"[通用650] 初始化完成 | 区服={lang} | 事件包={event_rules_file} | 队伍={team_desc} | 主控属性={decoded['element']} | "
            f"构筑={hc_tag} | 音符档位={Universal650State.base_note_tier}->{Universal650State.effective_note_tier}({eff_prof.name}) | "
            f"模式={'冲大毕业' if god_roll_mode else '常规'} | 12层体检={'开启' if enable_12f_abort else '关闭'} | "
            f"协奏调权={Universal650State.harmony_overrides_summary_text()} | "
            f"禁抓={sorted(forbidden) or '无'} | 规则数={len(priority_list)}"
        )
        return True


def _detect_current_party_from_image(image) -> int | None:
    """从编队界面 1280×720 截图读取当前队伍编号 1~6：
    通过顶部 6 个圆点的亮度极差（当前队伍为高亮白点 ~240，其余为暗点 ~62）零 OCR 精准定位，不受自定义队伍改名影响。
    """
    if image is None or getattr(image, "ndim", 0) < 3:
        return None
    h, w = image.shape[:2]
    if (h, w) != (720, 1280):
        try:
            from custom.climb_tower_neural.note_ocr import normalize_image
            image = normalize_image(image)
            h, w = image.shape[:2]
        except Exception:
            pass
    if h < 75 or w < 670:
        return None

    lums: list[float] = []
    for cx, cy in PARTY_DOT_CENTERS:
        patch = image[cy - 2 : cy + 3, cx - 2 : cx + 3, :3]
        if patch.size == 0:
            lums.append(0.0)
            continue
        # OpenCV/MaaFramework 默认 BGR，亮度近似用均通道或 BGR 权重均可（白点三通道均 >230，暗点均 <90）
        lums.append(float(patch.mean()))

    ranked = sorted(enumerate(lums, start=1), key=lambda kv: kv[1], reverse=True)
    best_idx, best_lum = ranked[0]
    second_lum = ranked[1][1]
    if best_lum >= 165.0 and (best_lum - second_lum) >= 45.0:
        return best_idx
    return None


@AgentServer.custom_action("u650_select_party")
class Universal650SelectPartyAction(CustomAction):
    """编队界面自动切换队伍：
    - target_party == 0 : 保持当前队伍不动；
    - target_party in 1..6 : 零 OCR 圆点定位（OCR 兜底），自动点击左右箭头精准切到目标队伍 1~6；
    - target_party == -1 : 按预设码解码出的 3 名旅人自动匹配对应队伍。
    """

    NAME_ROIS: dict[str, list[int]] = {
        "main": [540, 500, 210, 85],
        "sub1": [200, 460, 210, 80],
        "sub2": [880, 460, 220, 80],
    }

    _last_detect_from_dots: bool = False

    @classmethod
    def _detect_party_with_fallback(cls, context: Context, image) -> int | None:
        # 标题区域「队伍1~6」位于蓝天背景无角色/武器遮挡，优先使用无 expected 过滤的 OCR；
        # 仅在自定义队名不含数字或 OCR 未命中时，才回退到顶部 6 圆点亮度检测（避免高个/举武器角色遮挡圆点误判）。
        cls._last_detect_from_dots = False
        try:
            hits = _ocr_region(context, image, roi=PARTY_TITLE_ROI, expected=None, threshold=0.45)
            for hit in hits:
                m = re.search(r"([1-6])", hit.text or "")
                if m:
                    return int(m.group(1))
        except Exception:
            pass
        dot_idx = _detect_current_party_from_image(image)
        if dot_idx is not None:
            cls._last_detect_from_dots = True
        return dot_idx

    @staticmethod
    def _clean_name(txt: str) -> str:
        return re.sub(r"[\W_ー]+", "", txt or "")

    def _main_trekker_mismatches_preset(self, context: Context, image) -> tuple[bool, str, str]:
        """若预设码给出了旅人阵容，核验编队界面主控位（以及主控为空时的援护位）是否明显不符。"""
        order = Universal650State.trekker_order
        if not order:
            return False, "", ""
        want_main = self._clean_name(order[0])
        if not want_main:
            return False, "", ""
        try:
            ocr_res = _ocr_region(context, image, roi=self.NAME_ROIS["main"], threshold=0.45)
            rec = self._clean_name("".join(r.text for r in ocr_res))
        except Exception:
            rec = ""
        if rec:
            if rec == want_main or want_main in rec or rec in want_main:
                return False, rec, want_main
            return True, rec, want_main
        # 主控 OCR 为空时，顺带核验 sub1/sub2，防止高个角色或字体漏读导致放行错误编队
        if len(order) >= 3:
            want_subs = {self._clean_name(order[1]), self._clean_name(order[2])}
            matched_sub = ""
            for pos in ("sub1", "sub2"):
                try:
                    s_res = _ocr_region(context, image, roi=self.NAME_ROIS[pos], threshold=0.45)
                    s_rec = self._clean_name("".join(r.text for r in s_res))
                except Exception:
                    s_rec = ""
                if s_rec:
                    if any(s_rec == ws or ws in s_rec or s_rec in ws for ws in want_subs if ws):
                        matched_sub = s_rec
                    else:
                        return True, f"{pos}={s_rec}", "+".join(order)
            if matched_sub:
                return False, f"sub_ok={matched_sub}", want_main
        return False, "", want_main

    def _match_preset_party(self, context: Context) -> bool:
        order = Universal650State.trekker_order
        if len(order) < 3:
            return True
        want_main = self._clean_name(order[0])
        want_subs = {self._clean_name(order[1]), self._clean_name(order[2])}
        for step in range(6):
            if context.tasker.stopping:
                return False
            img = capture(context)
            hits_ok = 0
            for pos, roi in self.NAME_ROIS.items():
                ocr_res = _ocr_region(context, img, roi=roi, threshold=0.55)
                rec = self._clean_name("".join(r.text for r in ocr_res))
                if not rec:
                    continue
                if pos == "main":
                    if rec == want_main or want_main in rec or rec in want_main:
                        hits_ok += 1
                else:
                    if any(rec == ws or ws in rec or rec in ws for ws in want_subs if ws):
                        hits_ok += 1
            if hits_ok >= 3:
                cur_idx = self._detect_party_with_fallback(context, img)
                logger.info(f"[自动毕业爬塔] 已按预设码自动匹配到队伍{cur_idx or '?'} ({'+'.join(order)})")
                return True
            if step < 5:
                context.tasker.controller.post_click(*PARTY_RIGHT_ARROW).wait()
                time.sleep(0.95)
        logger.error(
            f"[自动毕业爬塔] 未在编队 1~6 中找到预设队伍({'+'.join(order)})，已安全停止。"
            "请先在游戏内编好对应 3 名旅人的队伍，或切换为「指定编队 / 使用当前游戏编队」后再启动。"
        )
        context.tasker.post_stop()
        return False

    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        target = int(Universal650State.target_party)
        if target == 0:
            return True
        if target == -1:
            return self._match_preset_party(context)
        if not (1 <= target <= 6):
            return True

        clicked_any = False
        for _ in range(12):
            if context.tasker.stopping:
                return False
            img = capture(context)
            Universal650SelectPartyAction._last_detect_from_dots = False
            cur = self._detect_party_with_fallback(context, img)
            from_dots = Universal650SelectPartyAction._last_detect_from_dots
            if cur == target:
                if clicked_any:
                    # 防止切队动画延迟/排队点击导致过冲：切过队后必须静置 0.55s 做二次稳定确认！
                    time.sleep(0.55)
                    img_settle = capture(context)
                    Universal650SelectPartyAction._last_detect_from_dots = False
                    cur_settle = self._detect_party_with_fallback(context, img_settle)
                    from_dots = Universal650SelectPartyAction._last_detect_from_dots
                    if cur_settle is not None and cur_settle != target:
                        logger.warning(
                            f"[自动毕业爬塔] 检测到切队延迟过冲（队伍 {target} -> 队伍 {cur_settle}），自动纠偏继续切换"
                        )
                        cur = cur_settle
                    else:
                        img = img_settle
            if cur == target:
                mismatch, got_main, want_main = self._main_trekker_mismatches_preset(context, img)
                if not mismatch and want_main and not got_main:
                    time.sleep(0.4)
                    img2 = capture(context)
                    mismatch, got_main, want_main = self._main_trekker_mismatches_preset(context, img2)
                logger.info(
                    f"[自动毕业爬塔] 编队核验: cur={cur} (from_dots={from_dots}), target={target}, "
                    f"ocr='{got_main}', want='{want_main}', mismatch={mismatch}"
                )
                if mismatch:
                    got_clean = re.sub(r"^lv\.?\d*", "", str(got_main or ""), flags=re.IGNORECASE).strip() or str(got_main)
                    logger.error(
                        f"[自动毕业爬塔] 编队 {target} 与预设不符（当前为「{got_clean}」，预设为「{want_main}」），已安全停止。"
                        f"请在程序中选择正确的编队编号，或在游戏内将编队 {target} 调整为预设队伍后再开始。"
                    )
                    context.tasker.post_stop()
                    return False
                if from_dots and want_main and not got_main:
                    logger.error(
                        f"[自动毕业爬塔] 编队 {target} 未能确认名牌与预设「{want_main}」一致，已安全停止。"
                        "请检查游戏画面及编队编号是否正确。"
                    )
                    context.tasker.post_stop()
                    return False
                logger.info(f"[自动毕业爬塔] 已确认位于目标队伍 {target}")
                return True
            if cur is None:
                logger.warning(f"[自动毕业爬塔] 未识别到当前队伍编号，向右尝试切换以寻找队伍 {target}")
                context.tasker.controller.post_click(*PARTY_RIGHT_ARROW).wait()
            else:
                # 环状最短路径：例如从 6 回 1 只需右点 1 次，避免长跳触发排队过冲
                right_steps = (target - cur) % 6
                if 1 <= right_steps <= 3:
                    context.tasker.controller.post_click(*PARTY_RIGHT_ARROW).wait()
                else:
                    context.tasker.controller.post_click(*PARTY_LEFT_ARROW).wait()
            clicked_any = True
            time.sleep(1.10)

        logger.warning(f"[自动毕业爬塔] 切换队伍 {target} 达到重试上限，将沿用当前界面继续")
        return True


@AgentServer.custom_action("u650_read_setup_and_start")
class Universal650ReadSetupAndStartAction(CustomAction):
    """在「秘纹组合」（点「开始战斗」前）零点击读取 3 张主位秘纹与开局初始音符，再点击开始战斗进塔."""

    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        # 抵达开打前「秘纹组合」屏即确认是全新 1 层开局：清理上次残余断点并从零计局
        if (
            Universal650State.resumed_from_checkpoint
            or Universal650State.resumed_without_checkpoint
            or Universal650State.shop_visits > 0
            or bool(State.owned_potentials)
        ):
            logger.info("[自动毕业爬塔] 检测到全新开局，已清空旧断点快照并重置单局状态")
            State.reset()
            Universal650State.reset_run()
            Universal650State.clear_checkpoint()

        need_discs = not Universal650State.concertos_discovered
        need_supply = not Universal650State.starting_note_counts
        if need_discs or need_supply:
            try:
                from custom.climb_tower_neural.note_ocr import normalize_image

                img = getattr(context.tasker.controller, "cached_image", None)
                if img is None:
                    img = capture(context)
                if img is not None:
                    norm_img = img if img.shape[:2] == (720, 1280) else normalize_image(img)
                    if need_discs:
                        _discover_concertos_from_setup_image(context, norm_img)
                    elif need_supply:
                        from custom.climb_tower_neural.note_setup_reader import read_setup
                        setup_res = read_setup(context, norm_img)
                        supply = {k: int(v) for k, v in (setup_res.get("starting_supply") or {}).items() if v is not None}
                        if supply:
                            Universal650State.starting_note_counts = dict(supply)
                            Universal650State.note_counts.update(supply)
                            for mid in Universal650State.core_note_ids:
                                Universal650State.starting_note_counts.setdefault(mid, 0)
                                Universal650State.note_counts.setdefault(mid, 0)
            except Exception as exc:
                logger.warning(f"[通用650] 开打前秘纹/供给读取流程异常，直接点击开始战斗: {exc}")

        Universal650State.save_checkpoint()
        logger.info(f"[通用650] 开局策略 | {Universal650State.experiment_settings_text()}")
        target_box = argv.box if argv.box else [1070, 640, 180, 50]
        click_box_center(context, target_box)

        # 防呆：若因窗口缩放/鼠标偏移误点到左侧「自动编队」弹出替换秘纹确认框，自动点「取消」并重按「开始战斗」
        try:
            time.sleep(0.45)
            after_img = capture(context)
            if after_img is not None:
                popup_hits = _ocr_region(context, after_img, roi=[320, 280, 640, 160], threshold=0.50)
                popup_txt = "".join(r.text for r in popup_hits)
                if "自动编队" in popup_txt or "替换当前秘纹" in popup_txt or "已有秘纹" in popup_txt:
                    logger.warning(
                        "[自动毕业爬塔] 检测到误触「自动编队」替换秘纹弹窗，自动点击「取消」保护当前秘纹并重按「开始战斗」"
                    )
                    cancel_hits = _ocr_region(
                        context,
                        after_img,
                        roi=[370, 460, 260, 85],
                        expected=["取消"],
                        threshold=0.50,
                    )
                    if cancel_hits and getattr(cancel_hits[0], "box", None):
                        click_box_center(context, cancel_hits[0].box)
                    else:
                        context.tasker.controller.post_click(499, 505).wait()
                    time.sleep(0.45)
                    # 重试点击「开始战斗」靠右中心，避开左侧「自动编队」按钮
                    context.tasker.controller.post_click(1180, 668).wait()
        except Exception:
            pass
        return True


@AgentServer.custom_action("u650_record_cap_abort")
class Universal650RecordCapAbortAction(CustomAction):
    """检测到游戏 100 条纪录满库弹窗时立即安全停机并给出明确提示，防止白打无法保存."""

    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        logger.error(
            "[自动毕业爬塔] 检测到游戏纪录数量已达 100 上限（继续爬塔将无法保存纪录），已自动安全停止。"
            "请先在游戏内「纪录管理」清理旧纪录后再重新开始！"
        )
        context.tasker.post_stop()
        return False
