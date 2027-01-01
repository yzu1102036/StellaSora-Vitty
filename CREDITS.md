# Credits & Attribution (来源与致谢)

台服分支沿用 [aerofrix/StellaSora-Vitty](https://github.com/aerofrix/StellaSora-Vitty) 的 GPL-3.0 授權。桌面版使用 [OpenCC Python Reimplemented](https://github.com/yichen0831/opencc-python)（Apache-2.0）轉換動態提示與日誌的顯示文字。

本项目整合了成熟的进程内 `MaaFramework v6` 爬塔流水线底座与 `v2.3.0+calibration` 离线 POMDP 校准模拟器，以下组件与规则清晰标注出处与开源许可：

1. **`maa_substrate/`（进程内 `maafw` 运行时引擎、爬塔图像模板与流水线、预设码解码、进店背包协奏扫描及冲顶决策核心）**
   - **`Yukikumo10/StellaSoraAutoTower` (SuperVita)** — MIT License（见 `maa_substrate/LICENSE_SuperVita.txt`）：提供 `runtime/maa_engine.py`、`runtime/bootstrap.py`、`runtime/state_bridge.py`、`files/agent/custom/climb_tower/auto_tower_ex/`（含 `ceiling_core.py`、`shop.py`、`shop_strategy.py`、`preset.py` 等）及 `resources/` 流水线。
   - **`MaaStellaSora/MaaStellaSora`** — MIT License（见 `maa_substrate/vendor/maastellasora_ct/LICENSE_MaaStellaSora.txt`）：提供 `vendor/maastellasora_ct/` 基础爬塔交互器、图像模板与 `det.onnx / rec.onnx` OCR 资源包。
   - **`MaaXYZ/MaaFramework` (`maafw`)** — LGPL-3.0（通过官方 PyPI `maafw` 动态库包调用）。
2. **`data/v2_3_0/`（v2.3.0+calibration 静态游戏数据表与机制/校准规格）**
   - 来源：用户整理的 `星塔爬塔_RL模拟器开发包_v2.3.0+calibration.zip`（提取自 `Hiro420/StellaSoraData` @ `1c6436d`、`ss-lua` @ `016dd2e`、`Melledy/Nebula` @ `bccdb91`，并融合 `Tower-Research` 与 `SuperVita` 160 局实机校准报告）。
3. **`src/stellasora_vita/belief.py` & `src/stellasora_vita/sim/`（POMDP 45 步路线、精确贝叶斯后验、E6 商店联合核与 CRN 基准评测）**
   - 机制模型参考：`dango636` / `beichen24a1/StellaSora-Tower-Research`（`state_space_e6_l49_npc_event_v3`, MIT）与 `SuperVita` `sim/calibration_report.md`。
4. **`src/stellasora_vita/perception/capture.py`（严格 `xtlr.exe` 进程路径校验句柄定位）**
   - 复用自用户自有旧仓库 `stellasora-tower-rl/python/stella_assist/vision/capture.py`。
5. **`src/stellasora_vita/policy/awei_formula.py` & `value_net.py`（阿维刷记录焚绝 877 主动卡位策略与 RTX 3060 POMDP 后验价值网络）**
   - 人类专家策略思路致谢：Bilibili UP主 **阿维art**《【星塔旅人】阿维的刷记录焚绝，学会记录把把80+》（`BV1jgu96BEHe`：开局高跨度抓牌与 650 博弈、1 级机制牌严锁免改档、**877 机制主动卡位降权法**、一店保留两次刷新补货、禁买 400/320 币 15 音符包、45 币半价短板音符稳彩、180 档强化机防 `4->5` 溢出与 `5->6` 清池）。
   - `data/models/awei_valuenet_v1.npz`：基于 `v2.3.0+calibration` POMDP 模拟器在本地 NVIDIA RTX 3060 (CUDA) 上通过两轮策略迭代训练的三头后验状态价值网络。
