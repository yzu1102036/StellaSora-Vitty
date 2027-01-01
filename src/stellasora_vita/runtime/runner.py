"""Live full-auto / single-run / dry-run tower execution loop."""

from __future__ import annotations

import time
from dataclasses import dataclass

from stellasora_vita.contracts import (
    ActionActuator,
    ActionType,
    DecisionPolicy,
    DomainAction,
    TransitionStatus,
    UIExecutionPlan,
)
from stellasora_vita.perception import rois
from stellasora_vita.perception.capture import WindowCapturer
from stellasora_vita.perception.recognizer import FrameRecognizer, SceneType
from stellasora_vita.perception.synchronizer import StateSynchronizer
from stellasora_vita.runtime.actuator import (
    EmergencyStopTriggered,
    WindowNotFocusedError,
    is_f10_pressed,
)
from stellasora_vita.runtime.episode_logger import RunEpisodeLogger
from stellasora_vita.runtime.verifier import verify_transition


@dataclass(frozen=True, slots=True)
class RunnerConfig:
    mode: str = "dry_run"            # "dry_run" | "single_run" | "loop"
    max_runs: int = 1
    poll_interval_sec: float = 0.45
    verify_wait_sec: float = 3.0
    max_click_retries: int = 1


class AutoTowerRunner:
    """Safe polling controller connecting capture -> recognizer -> policy -> actuator -> verifier."""

    def __init__(
        self,
        *,
        capturer: WindowCapturer,
        recognizer: FrameRecognizer,
        synchronizer: StateSynchronizer,
        policy: DecisionPolicy,
        actuator: ActionActuator,
        logger: RunEpisodeLogger,
        config: RunnerConfig,
    ) -> None:
        self.capturer = capturer
        self.recognizer = recognizer
        self.sync = synchronizer
        self.policy = policy
        self.actuator = actuator
        self.logger = logger
        self.cfg = config

    def run(self) -> None:
        print(f"[INFO] Starting stellasora-vita mode={self.cfg.mode} policy={self.policy.policy_id} (Press F10 to stop)")
        runs_done = 0
        try:
            while runs_done < self.cfg.max_runs:
                if is_f10_pressed():
                    raise EmergencyStopTriggered("F10 pressed")
                bgr, rect = self.capturer.grab()
                if bgr is None or rect is None:
                    print("[WAIT] Waiting for StellaSora.exe window...")
                    time.sleep(1.5)
                    continue

                obs = self.recognizer.recognize(bgr, current_coins_hint=self.sync.state.coins.value_or(400))
                self.sync.observe(obs)

                if obs.scene == SceneType.CLICK_CONTINUE:
                    click_xy = (
                        rect.norm_center_to_screen(rois.ROI_MODAL_CONFIRM)
                        if obs.raw_title == "modal_confirm_leave"
                        else rect.norm_point_to_screen(0.50, 0.92)
                    )
                    cont_plan = UIExecutionPlan(
                        domain_action=DomainAction(ActionType.EXIT_SUBMENU),
                        click_sequence=(click_xy,),
                        expect_scene_exit=True,
                        description=obs.raw_title or "点击空白处继续",
                    )
                    try:
                        self.actuator.execute(cont_plan)
                    except WindowNotFocusedError:
                        print("[WAIT] Please focus the StellaSora.exe game window (waiting 1.5s)...")
                        time.sleep(1.5)
                    else:
                        time.sleep(0.55)
                    continue

                ctx = self.sync.build_context(obs)
                if ctx is None:
                    time.sleep(self.cfg.poll_interval_sec)
                    continue

                decision = self.policy.decide(ctx)
                top = decision.ranked[0]
                print(
                    f"[F{self.sync.state.floor:02d}][{obs.scene.value}] "
                    f"{decision.chosen.type.value}(slot={decision.chosen.slot_index}) | {top.reason}"
                )

                if decision.chosen.type == ActionType.HALT_MANUAL:
                    self.logger.log_decision(scene=obs.scene.value, state=self.sync.state, decision=decision)
                    print("[HALT] Protective halt triggered — manual intervention required.")
                    return

                if obs.scene == SceneType.SETTLEMENT:
                    self.logger.log_settlement(
                        build_rank=obs.settlement_rank.value if obs.settlement_rank.is_known else None,
                        build_score=obs.settlement_score.value if obs.settlement_score.is_known else None,
                        verdict=decision.chosen.type.value,
                    )
                    runs_done += 1
                    if self.cfg.mode in ("dry_run", "single_run") or decision.chosen.type == ActionType.SETTLE_SAVE:
                        print(f"[DONE] Settlement reached ({decision.chosen.type.value}); stopping cleanly.")
                        return
                    self.sync.reset_run()
                    time.sleep(1.0)
                    continue

                plan = self.sync.plan_ui_execution(decision.chosen, obs, rect)
                if self.cfg.mode == "dry_run":
                    self.actuator.execute(plan)
                    self.logger.log_decision(scene=obs.scene.value, state=self.sync.state, decision=decision)
                    time.sleep(self.cfg.poll_interval_sec)
                    continue

                # Live click + post-action verification (MaaStellaSora 3s recheck, max 1 retry)
                status = TransitionStatus.UNCHANGED_RETRY
                coin_delta: int | None = None
                not_focused = False
                for attempt in range(self.cfg.max_click_retries + 1):
                    try:
                        self.actuator.execute(plan)
                    except WindowNotFocusedError:
                        print("[WAIT] Please focus the StellaSora.exe game window (waiting 1.5s)...")
                        time.sleep(1.5)
                        not_focused = True
                        break
                    time.sleep(0.8 if attempt == 0 else self.cfg.verify_wait_sec)
                    after_bgr, _ = self.capturer.grab()
                    if after_bgr is None:
                        status = TransitionStatus.AMBIGUOUS_HALT
                        break
                    after_obs = self.recognizer.recognize(after_bgr, current_coins_hint=self.sync.state.coins.value_or(400))
                    status = verify_transition(plan, obs, after_obs)
                    if obs.coins.is_known and after_obs.coins.is_known:
                        coin_delta = (after_obs.coins.value or 0) - (obs.coins.value or 0)
                    if status == TransitionStatus.CONFIRMED:
                        self.sync.commit_confirmed_action(decision.chosen, obs)
                        break
                    if status == TransitionStatus.AMBIGUOUS_HALT:
                        break
                    print(f"[RETRY] Action not confirmed after attempt {attempt + 1}, waiting {self.cfg.verify_wait_sec}s...")
                    time.sleep(self.cfg.verify_wait_sec)

                if not_focused:
                    continue
                self.logger.log_decision(
                    scene=obs.scene.value,
                    state=self.sync.state,
                    decision=decision,
                    transition=status,
                    observed_coin_delta=coin_delta,
                )
                if status != TransitionStatus.CONFIRMED:
                    print(f"[HALT] Post-click verification failed ({status.value}); stopping to prevent misclicks.")
                    return

        except EmergencyStopTriggered as exc:
            print(f"[E-STOP] {exc}")
