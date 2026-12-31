# 星塔爬塔 · 离线 RL 模拟器开发包（tower_sim_kit）

> **给接手的 AI 程序员**：这是一份自包含的「机制规格 + 机器可读数据 + 交接说明」，
> 目标是让你实现一个**离线、可高速并行**的强化学习训练环境，复刻手游《星塔旅人》(StellaSora) 的
> **星塔探索（StarTower）肉鸽爬塔**玩法，用来训练构筑决策策略——**替代在真实游戏里跑局（太慢）**。
> 你不需要接触游戏客户端，也不需要联网；全部所需知识已在本包内。

---

## 1. 这是什么 / 为什么

- 星塔爬塔 = 单局肉鸽构筑：带 3 角色 + 6 秘纹进塔，逐层推进房间（战斗/事件/商店/强化机/潜能/音符/命运卡），
  局内积累潜能等级、音符、协奏、金币、队伍等级，通关后沉淀为一条「纪录(Build)」并算「评分(score)」。
- 对 RL 是**两层决策**：①构筑层（离散，规则已完整恢复，**建议先做**）②战斗层（连续，C#黑盒，**建议先抽象**）。
- 本包把构筑层所需的全部配置表清洗成 JSON，把机制写成精确规格，并给出官方自动决策 baseline 与 RL 接口建议。
- 战斗层用「胜率/时长 = f(构筑评分, 怪物模板, 难度)」代理模型后，单局可毫秒级完成、数千局并行——这正是离线训练的意义。

## 2. 阅读顺序（务必按此）

1. **本 README**（你在读的）——总览与文件地图。
2. **`data/meta.json`**——版本/来源、关键常量（带来源+置信度）、决策点、未知项、Nebula 偏差清单。**先读这个建立全局。**
3. **`SPEC.md`**——权威机制规格（仅星塔）：单局结构、状态、各系统算法、评分公式、RL 接口、baseline、验证清单。**实现时逐节对照。**
4. **`CALIBRATION.md`**——⚠️ 实机校准层（Tower-Research 状态空间 + SuperVita 160 局实测）：完整 RNG 链、隐藏保底、贝叶斯后验、验证目标。**凡与 SPEC 冲突以此为准**；8 处修正见其 §15。实现随机机制前必读。
5. **`DATA_DICTIONARY.md`**——33 个 JSON 的逐表字段说明 + 表间 join 图。**写数据加载器时查。**
6. 需要深挖原始证据时：`ref/`（三个仓库，见 §6）与 `docs/星塔旅人_爬塔机制拆解.md`（完整人类可读拆解，含其他模式）。

## 3. 文件地图

```
tower_sim_kit/
├─ README.md              ← 本文件（交接说明）
├─ SPEC.md                ← 机制规格书（实现依据，含验证清单§14）
├─ CALIBRATION.md         ← 实机校准层（冲突时优先于SPEC；RNG链/保底/验证目标）
├─ DATA_DICTIONARY.md     ← 数据字典（逐表字段 + join 图）
├─ extract.py             ← 数据提取脚本（可复现，仅标准库）
├─ extract_enums.py       ← 枚举提取脚本
├─ build_meta.py          ← meta.json 生成脚本
└─ data/                  ← 33 个 JSON（模拟器直接加载）
   ├─ meta.json           ← 元数据 + 关键常量 + 未知项（先读）
   ├─ enums.json          ← 23 个游戏枚举（name→value）
   ├─ config.json         ← Config 爬塔子集（扁平 {键:值}，67键）
   ├─ _manifest.json      ← 各表行数（完整性校验）
   ├─ towers/tower_groups/stages/combos/floorsets/floors.json   ← 塔/层序骨架
   ├─ potentials/char_potentials.json                         ← 潜能 + 角色池
   ├─ sub_note_skills/sub_note_drop_groups/disc_promote_groups.json ← 音符
   ├─ secondary_skills/discs.json                             ← 协奏 + 秘纹
   ├─ events.json                                             ← 28事件全链(选项+结果+效果枚举)
   ├─ growth_nodes/growth_groups/quests.json                  ← 局外科技树
   ├─ team_exp/floor_exp/build_rank/shop_goods.json           ← 经验/评分/商店
   ├─ characters/fate_cards.json                              ← 角色/命运卡
   └─ monster_born_groups/enemy_sets/monsters/monster_templates/monster_adjust/attribute_limits.json ← 怪物(战斗抽象)
```

## 4. 建议的实现路线（里程碑）

**M0 数据加载器**：按 DATA_DICTIONARY 加载 33 表，建立 join 索引（char_potentials→potentials、
discs.SecondarySkillGroupId→secondary_skills.GroupId、towers→stages→floorsets 等）。用 `_manifest.json` 校验行数。

**M1 构筑层状态机（无战斗）**：实现 SPEC §1.3 的简化房间序列 + §2 状态 + §3-5 各决策点（含合法性掩码）。
战斗房先用「必胜/固定时长」占位。跑通一整局并生成 Build。

**M2 评分与奖励**：实现 SPEC §8.1 评分公式（普通潜能60×级/特殊180/音符15×级/协奏120×级）+ §8.2 BuildRank。
按 §11.2 做 reward shaping（评分增量稠密奖励 + 终局评分）。**用 §14 验证清单逐条对账。**

**M3 协奏激活**：实现 SPEC §4.3 算法（仅主位秘纹槽0-2的 SecondarySkillGroupId1/2，取最高达标级）。这是评分大头，务必正确。

**M4 战斗代理模型**：用 SPEC §7.3 的 f(build_score, team_level, monster_stats, VD, hp) 替换占位；
怪物数据已备（monster_templates 等）。可先用单调启发式，再用官方自动战斗采样拟合。

**M5 RL 训练**：按 §11.1 Gymnasium 接口 + 动作掩码 + 向量化并行。baseline = 官方 AutoDecision（§10）。
课程：低难度+全科技 → 逐步开放。评估：平均评分 / BuildRank≥31比例 / 通关率 / 票根效率。

**M6（可选）局外维度**：科技树作为配置开关集合（§9，全解锁路径固定）；票根周上限（§5.2）影响重复跑图收益。

## 5. 必须注意的坑（已裁决，别踩）

- **精度**：技能/buff 系数是原始整数，**×1e-4** 才是真实比例（540000→54%，不是540%/5400%）。见 meta.precision_constants。
- **初始金币=基础200+科技**（Nebula 漏了基础200必须补；满科技校准默认400，CALIBRATION §3）。
- **强化机费用**：基础数组 [120,180,240,320,400,600,800]；节点9整局首次免费+节点10每次−60 → 实付 0,60,120,180,260,340,540,740。**每进新商店重置、仅整局首次免费**（CALIBRATION §6.3）。**别用 Nebula 的线性近似**。
- **潜能刷新=40币**（无限次、受金币约束）；**商店补货=100币/次、每局≤2**（纠正社区50币假设，CALIBRATION §5.2/§7）。
- **强化+2/额外+50 是隐藏计数保底**（非独立概率）；全候选升级需贝叶斯后验（CALIBRATION §6/§8/§10）。
- **事件105(650赌局)**=三抽保底30/65/100中奖重置（平稳胜率51.41%），仅F5前（CALIBRATION §9.5）。
- **音符基础掉落**校准 normal3.47/elite5.55/boss7.97（SuperVita 160局，CALIBRATION §13）。
- **首pick必特殊潜能**（第1层 & 每Boss后）；其余≈12.5%；每角色特殊≤2；特殊不可刷新。
- **精英战后**=100%**概率**恢复**50%HP+50%能量**（不是"100%回血"）。
- **精英经验**大关2+=200（Nebula恒100是偏差）；队伍等级上限20。
- **票根每周一0点重置**（不是每日）。
- **协奏**=特定音符种类组合达标（不是"同色音符"）；仅主位秘纹提供。
- **秘纹主/辅位**由 SecondarySkillGroupId1>0 区分（不是Id前缀；Disc Id全以2开头）。
- **"保31/36级"**=BuildRank评分档（9000/10650），不是队伍等级。
- **事件**用 events.json 全链28事件（Nebula只有13且效果有出入）。
- **Nebula 共11处偏差**（meta.nebula_known_bugs / SPEC §13.1）——可参考其状态机骨架，**不要照抄数值**。
- 置信度标记 `[确认]/[推断]/[需验证]/[未找到]`：未知项（SPEC §12）必须按建议假设实现并**显式标注**，便于日后实测校正。

## 6. 数据来源与复现 / 更新

- **数据版本 v2.3.0+calibration**，来自三个社区仓库（已 clone 到 `../ref/`，只读）+ 两个校准源（见 CALIBRATION.md）：
  - `ref/StellaSoraData`@1c6436d（游戏配置解包，CN/bin + zh_CN 文本）
  - `ref/ss-lua`@016dd2e（客户端 Lua，机制/枚举/baseline）
  - `ref/Nebula`@bccdb91（Java 服务端模拟器，状态机/经济/掉落参考）
  - 校准：`StellaSora-Tower-Research`(beichen24a1) StateSpace.md（状态空间工作假设）+ `StellaSoraAutoTower`(Yukikumo10/SuperVita) calibration_report.md（160局实测）
- **复现提取**（需 `../ref/` 存在；仅 Python 标准库）：
  ```
  python extract.py        # 重新生成 data/ 下 30 个表 + config + _manifest
  python extract_enums.py  # 重新生成 data/enums.json
  python build_meta.py     # 重新生成 data/meta.json
  ```
  脚本内路径指向 `../ref/StellaSoraData/CN`；如仓库位置不同，改 extract.py 顶部 BASE。
- **游戏更新后如何刷新**：在 `../ref/` 三仓库 `git fetch && git reset --hard origin/main`
  （上游会 force-update，`git pull` 可能报 unrelated histories，用 reset），再跑上面三个脚本。
  对比 `_manifest.json` 行数变化与 SPEC 结论；本包 v2.2.0→v2.3.0 仅新增角色166/潜能/协奏/秘纹，核心机制未变。
- **中文文本**：必须按 UTF-8 读（PowerShell 默认 GBK 会乱码并破坏 JSON）；脚本已用 utf-8。

## 7. 范围边界

- **只含星塔探索 StarTower**（引擎名 FixedRoguelike）。无限塔/总力战/擂台/灾变/区域Boss 等其他模式**不在本包**
  （它们复用 Build 但规则独立；如需见 docs 总文档 §11）。
- 战斗层精细公式（C#）未完全恢复，本包提供怪物数据 + 重建管线 + 代理模型建议（SPEC §7）。
- 未包含的表清单见 DATA_DICTIONARY 末尾（_MainSkill/EffectValue/BuffValue/Skill/地图/事件权重等）。

## 8. 验收

实现完成后，跑 SPEC §14 验证清单逐条对账；再用官方 AutoDecision baseline 对比期望评分。
**再按 CALIBRATION §13 实机目标对账**：f5/f12/f19/f20金币、final_score均值~9462、rainbow≥9000率~82%、650胜率~47-51%、音符总数~190。
若某项与规格不符，先查 meta.json 的来源与置信度，再回 ref/ 原始证据核对，**不要臆测**；SPEC 与 CALIBRATION 冲突时以 CALIBRATION 为准。

---
*本包由 lead 于 2026-12-27 基于 v2.3.0 数据 + 实机校准层整理。机制裁决记录见 SPEC 附录A；校准与8处修正见 CALIBRATION.md；完整拆解见 docs/星塔旅人_爬塔机制拆解.md。*
