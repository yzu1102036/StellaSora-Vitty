# 星塔爬塔（StarTower Roguelike）离线模拟器 · 机制规格书 SPEC

> **版本**：游戏数据 v2.3.0（StellaSoraData@1c6436d / ss-lua@016dd2e / Nebula@bccdb91）。
> **范围**：仅「星塔探索 StarTower」肉鸽爬塔（引擎内部名 FixedRoguelike，FormationEnterType=2）。
> 不含无限塔/总力战/擂台/灾变/区域Boss等其他模式。
> **用途**：交给 AI 程序员据此实现一个**离线、可高速并行**的 RL 训练环境，替代在真实游戏里跑局。
> **配套**：`data/`（33 个机器可读 JSON）、`DATA_DICTIONARY.md`（逐表字段）、`README.md`（交接说明）。
> **置信度标记**：`[确认]`=配置/代码直接证据；`[推断]`=由证据重建；`[需验证]`=有出入待实测；`[未找到]`=黑盒。
> 所有数值常量集中在 `data/meta.json`（含来源与置信度），本文不重复罗列原始表，只讲**规则与算法**。

> **⚠️ 校准层优先（v2.3.0 + calibration）**：本 SPEC 的随机机制原基于 Nebula 社区模拟器推断（低证据级）。
> 现已并入实机校准层 **`CALIBRATION.md`**（Tower-Research 状态空间 + SuperVita 160 局实测）。
> **凡冲突以 CALIBRATION.md 为准**（实机校准 > Nebula 推断）。8 处修正清单见 CALIBRATION §15，要点：
> ①开局金币=基础200+科技节点(满科技校准400)；②强化机费用**每进新商店重置**、仅整局首次免费；
> ③潜能刷新=40币；④事件105三抽保底30/65/100中奖重置；⑤潜能抽取完整RNG链(角色权重/部分交换/P/Q/h 49/100 cap10)；
> ⑥强化+2与额外+50为隐藏计数保底+贝叶斯后验；⑦事件出现两个竞争模型；⑧商店E6联合核+音符掉落3.47/5.55/7.97。

---

## 0. 给实现者的总览（先读这段）

星塔爬塔是一个**单局肉鸽构筑**过程：玩家带 3 名角色（1 主控 + 2 援护）+ 6 张秘纹进入一座塔，
逐层推进房间（战斗/事件/商店/强化机/潜能选择/音符选择/命运卡），在局内积累**潜能等级、音符、协奏、金币、队伍等级**，
通关后把这一局的构筑沉淀为一条**纪录（Build）**并计算**评分（score）**。评分决定 BuildRank 档位（社区"保31/36级"）。

**对 RL 而言这是一个两层决策问题：**
1. **构筑层（离散决策，建议先做）**：潜能三选一/刷新、音符包选择、商店买/补货、强化机、事件选项、命运卡。
   官方自带一个纯 Lua 评分排序器 `StarTowerAutoDecision.lua`（见 §10），是**现成的 baseline 与动作合法性参考**。
2. **战斗层（连续操作，C# 黑盒）**：走位/技能/闪避。伤害公式不可完全恢复（§7）。
   **建议先抽象战斗**为「胜率/时长 = f(构筑评分, 怪物模板, 难度)」的代理模型，把训练算力集中在构筑层。

**为什么能离线高速跑**：构筑层的全部规则（掉落池、评分公式、经济、科技、事件链）都已从配置+客户端Lua+服务端模拟器Nebula
完整恢复（见各节置信度）。战斗层用代理模型后，单局可在毫秒级完成，可并行数千局——这正是"真游戏里跑太慢"的解法。

**现成骨架**：`ref/Nebula`（Java 服务端模拟器）已实现状态机/经济/掉落/协奏/评分，可直接参考或移植，
但有 11 处已知偏差（§11.2 清单），**不要照抄**。本规格已逐条裁决冲突（附录A）。

---

## 1. 单局结构（房间骨架）

### 1.1 层级关系
```
StarTowerGroup(4组)
  └─ StarTower(25座塔: Id 102-109 / 202-209 / 302-309 / 401)
       每塔: GroupId, Difficulty, ValueDifficulty(VD), StageGroupIds[], FloorNum[],
             EET[](推荐属性), NotEET[](不推荐), SubNoteSkillDropGroupId, FirstAward, PreConditions
       └─ 大关 Stage (StarTowerStage 475行: {Id, Stage, GroupId, Floor, GuaranteedMapId, GuaranteedMonsterPlanId})
            └─ 层 Floor (StarTowerFloor 69行 / StarTowerFloorSet 307行: 怪物组+玩法类型)
                 └─ 房间 Room (战斗/事件/商店/强化机/潜能/音符/命运卡)
       层序由 StarTowerCombo(26行: {Id, BattleLvs[]}) 把 FloorSet 串成每塔的推进序列
```
- **塔 Id 编码**：百位=组（1/2/3/4），个位=难度序。401=组4序章塔（5层单难度，固定队伍，奖励扭蛋演出）。
- **难度 VD（ValueDifficulty）**：玩家进入时选择，决定怪物强度/掉落/评分基准。`[确认]`
- **房间类型**：`StarTowerStage` 的战斗房**无显式 RoomType 字段**（缺省=0=战斗）；事件/商店等由地图配置
  `StarTowerMap` + 客户端 `BaseRoom/BattleRoom/EventRoom` 决定。`[确认]`
- **地图生成是客户端行为**：Nebula 不做地图生成（直接接收客户端 MapId）。`[确认]`
  → **模拟器建议**：用 Stage/FloorSet/Combo 派生一个**简化但合法的房间序列**（见 §1.3），不必复刻客户端随机地图。

### 1.2 房间类型语义（`data/meta.json:room_type_map`）
| 房间 | 说明 | 关键数据 |
|---|---|---|
| 普通战斗 | LevelType 1，清怪 | floors/floorsets/enemy_sets/monster_* |
| 精英/Boss | LevelType 2；每大关末 Boss | floorsets + monster_born_groups |
| 事件 | starTowerEventType: Treasure1/Strengthen2/Exchange3/Basics4 | events.json（28事件全链）|
| 商店 | 买潜能/音符/协奏材料 | shop_goods.json（8货架组）|
| 强化机 | 花钱升级潜能/音符 | meta.strengthen_machine_cost_array |
| 潜能选择 | 战斗后三选一 | potentials/char_potentials |
| 音符选择 | 选音符包 | sub_note_skills/sub_note_drop_groups |
| 命运卡 | 选/激活命运卡 | fate_cards.json（234张）|

### 1.3 推荐的简化房间序列（模拟器可直接采用）`[推断]`
每大关：`[若干普通战斗房（穿插事件/商店/强化机）] → 精英房 → Boss房`；
- 每次战斗胜利后：触发**潜能三选一**（首pick/Boss后首pick必特殊，§3.3）+ **音符掉落**（§4）。
- 大关之间：队伍经验结算（§6）、HP/能量恢复（§6.3）。
- 最终 Boss 通关：生成 Build + 评分（§8）。
- 事件/商店/强化机的出现位置与次数：官方由地图权重决定（`HighRiskRoomWeightList`/`HighRiskRoomAppearMinFloor` 等 Config）。
  **现有两个实机校准模型（竞争假设，CALIBRATION §8.3/§14）**：①Tower-Research k值递增 min(30k,100)/101，仅F1/3/10/14/17检查+3固定事件；
  ②SuperVita 每战斗房30%战后事件（11房，期望6.23≈实测6.18）。难度8满科技参考路线（20层45指令4商店）见 CALIBRATION §2。`[校准/竞争假设]`

---

## 2. 状态定义（Observation / 内部状态）

一局完整的内部状态（建议 Gymnasium `obs` 由此编码）：
```
tower_id, difficulty_VD, stage(大关), floor(层), room_type
team_level, team_exp                         # 队伍等级上限20 (§6)
coins                                        # 辉光币，基础200+科技(满科技校准400) (§5.1, CALIBRATION §3)
potentials: {potential_id -> level}          # 潜能等级 (§3)
special_count_per_char: {char_id -> n}       # 每角色特殊潜能≤2
notes: {note_id -> count}                    # 音符持有 (§4)
active_concertos: {secondary_skill_id -> level}  # 激活协奏 (§4.3)
hp_ratio, energy                             # 生存 (§6.3)
discs: [6]（槽0-2主位/槽3-5辅位）            # 秘纹配置 (§4.4)
fate_cards: [激活/持有]                      # 命运卡 (§5.4)
reroll_left_potential, reroll_left_shop      # 剩余刷新/补货次数
shop_shelf: [goods]                          # 当前商店货架
tech_unlocked: set(node_id)                  # 局外科技解锁集合 (§9)
build_score（可实时计算，§8.1）
```
- **局外维度**：科技树（§9）全解锁路径固定（任务链），可作为模拟器的**配置开关集合**而非每局决策；
  票根周上限（§5.2）影响重复跑图的收益期望。
- **合法性约束**（动作掩码必须体现）：特殊潜能不可刷新；已满级潜能不入池；每角色特殊≤2；
  补货≤2 `[需验证]`；事件一次性；问答正确项必含。

---

## 3. 潜能系统（Potential）

### 3.1 数据
- `data/potentials.json`（1365张）：字段 `Id, CharId, BranchType, MaxLevel, BuildScore, IType, Param1-4, BriefDesc, Desc...`
  - **BranchType**（`enums.BranchType`）：Master1=主控 / Assist2=援护 / Common3=通用。
  - **BuildScore**：普通=60×等级（满级9→540）；特殊=180（固定）。`[确认]`
  - **效果**在 `Param1-4`，形如 `"Effect,LevelUp,10350501,EffectTypeParam1,HdPct"`：
    引用 EffectValue/BuffValue 表 + `effectAttributeType` 枚举（`data/enums.json`，97项）。
    系数为原始整数，**×IntFloatPrecision(1e-4)** 得真实比例，UI 再 ×100 加 `%`。
    例：raw 540000 → 0.54 → "54%"（**不是** 540%/5400%）。`[确认 utils.lua:1056]`
- `data/char_potentials.json`（47行）：每角色的潜能池（含 v2.3.0 新角色166）。`[确认]`

### 3.2 潜能池与分支
- 每角色潜能分**主控/援护/通用**三支；进入某塔时按角色+分支构成候选池。
- `charperkType`：Branch1/Basics2；`potentialBuild`：PotentialBuild1/2/Common3（构筑槽位）。`[确认]`
- 已满级（MaxLevel）潜能不再入池。`[确认]`

### 3.3 三选一与刷新（核心决策）
- 战斗后给 3 个候选潜能，选 1 个使其等级+1（新潜能则置1）。
- **首pick必特殊**：第1层首次选择、以及每个 Boss 后首次选择，**必为特殊潜能**；其余 pick 特殊概率≈12.5%。
  `[确认 Nebula StarTowerBattleCase.java:83-95 注释"always special"]`
  （注意：Nebula 方法名里的 "rare" = 客户端的"特殊"，术语对应见附录A#4。）
  ⚠️ 完整抽取 RNG 链（角色权重/已有候选二项/品质裁剪/部分交换/P/Q/h 旗标 49/100、cap10）见 **CALIBRATION §4**；核心/特殊日程口径差异见 CALIBRATION §2/§14。
- **特殊潜能每角色≤2**；特殊潜能**不可刷新**。`[确认]`
- **刷新**：科技节点1（ReRollPotential）解锁后可用；**消耗 40 金币**、无限次（受金币约束）；候选含特殊时不可刷新。`[确认解锁 / 校准价40 CALIBRATION §5.2]`
- 官方 baseline 评分规则见 §10.2（DecidePotential）。

### 3.4 潜能修改器（局外，零和）
- Item35012×1：潜能等级在潜能间重分配，**最多移动5级**，totalAdd==totalReduce，减点最低1。
  **不是净增加**；每条纪录只能改一种（潜能/音符互斥）；锁定纪录不可改。`[确认 BuildModifierPotentialCtrl]`

---

## 4. 音符 / 协奏 / 秘纹

### 4.1 音符（SubNoteSkill）
- `data/sub_note_skills.json`（13种基础音符）+ `sub_note_drop_groups.json`（34掉落组）+
  `disc_promote_groups.json`（1098晋升组，源表 SubNoteSkillPromoteGroup）。
- 音符有**等级**（count 累积升级）；评分贡献 = 等级×15。`[确认]`
- **掉落加权未导出**：Config 有 `SubNotePrimaryDropProbe=8000`、`SubNotePrimaryWeightArea`、`SubNoteSecondaryWeightArea`，
  但加权算法在 C#。`[未找到]` → **建议假设**：均匀随机 Id（Nebula 做法），或对 WeightArea 做敏感性分析。
- **校准基础掉落量**（SuperVita 160局解对齐方程）：normal=3.47 / elite=5.55 / boss=7.97（14战斗层共72.48基础音符）。
  elite/boss 超社区先验范围，以实机为准但标注争议。CALIBRATION §13。`[校准]`
- Nebula 基础掉落概率=1.0（必掉），官方可能更低；低难度下科技加成节点无效化。`[需验证]`

### 4.2 音符修改器（局外，零和）
- Item35013×1：音符在种类间重分配，**最多移动15个**，totalAdd==totalSub。`[确认 BuildModifierNoteCtrl]`

### 4.3 协奏（SecondarySkill / Concerto）—— 重要评分来源
- `data/secondary_skills.json`（871行=175组×5级+特殊9001）：字段 `Id, GroupId, Level, NeedSubNoteSkills, Score, EffectId, Param1-4`。
  - **Id 编码**：GroupId(5位)+Level(2位)，如 3001101 = 组30011 第1级。组30011含3001101-05。`[确认]`
  - **NeedSubNoteSkills**：JSON `{note_id: 需求数量}`（已解析为对象），2-3种音符，阈值每级+15/种。
  - **Score**=120×级。`[确认]`
- **激活算法**（`Nebula SecondarySkillDef.calculateSecondarySkills`，客户端 DiscData.lua:79-85 一致）`[确认]`：
  ```
  取前3张秘纹(槽0-2，主位)；每张读 SecondarySkillGroupId1 / SecondarySkillGroupId2 (>0 才计)
  对每个 group_id：在 secondary_skills 中找 GroupId==group_id 的所有级，
                  从高到低取第一个「NeedSubNoteSkills 全部达标」的级（每种音符 curCount>=reqCount）
  激活的协奏计入评分（120×级）与战斗效果（EffectId）
  ```
- **仅主位秘纹提供协奏**；辅位秘纹无 SecondarySkillGroupId1/2。`[确认]`
- 术语澄清：协奏≠"同色音符"，而是**特定音符种类组合达标**（附录A#6）。

### 4.4 秘纹（Disc）
- `data/discs.json`（116张，Id 全部以2开头：211xxx/213xxx…）。字段：
  `Id, EET, Tags, MainSkillGroupId, SecondarySkillGroupId1/2, SubNoteSkillGroupId, AttrBaseGroupId, AttrExtraGroupId, PromoteGroupId, StrengthenGroupId...`
  - **主/辅位由是否带 SecondarySkillGroupId1>0 区分**（不是 Id 前缀！总文档"3xxx/4xxx=主位"指的是
    **SecondarySkillGroupId/SubNoteSkillGroupId 的前缀**，不是 Disc Id）。`[确认 已裁决]`
  - `MainSkillGroupId` → `_MainSkill` 表（秘纹自身主技能，随星级 nStar+1 取级）。
  - `SecondarySkillGroupId1/2` → 协奏组（直接=SecondarySkill.GroupId）。
  - `SubNoteSkillGroupId` → 音符来源组。
- 6 槽：0-2 主位（提供协奏），3-5 辅位（提供音符/属性）。`StarTowerDiscExtraSubSlotCount=1`（科技可加辅位）。`[确认]`
- 秘纹是**局外养成**对象（升级/晋升/限界突破），局内读取其配置；模拟器可把秘纹配置作为**初始条件/超参**。

---

## 5. 经济 / 商店 / 强化机 / 命运卡

### 5.1 金币（辉光币 StarCoin）
- 基础 **200**（`Config.StarTowerInitialCornNumber`）+ 科技 `EnterTowerGetCoins`(eff11) 节点加成（+50/+100/+200 三档，不同分支）。
  **满科技校准默认 400**（Tower-Research/SuperVita）。Nebula 漏了基础200必须补；科技加成层见 CALIBRATION §3。`[确认基础 / 校准400]`
- 来源：战斗掉落、事件、科技节点（EnterTowerGetCoins11/DropExtraGetCoins12）。
- 用途：商店购买、补货、潜能刷新、强化机。

### 5.2 票根（入场券，周上限）
- **每周一0点重置**（nWeek==1 才清零），**不是每日**。上限 = WorldClass.RewardLimit + 科技节点。`[确认 PlayerStarTowerData.lua:824-831,745-775]`
- 影响重复跑图的收益期望（局外约束）。Nebula 简化为基础2000。`[需验证]`

### 5.3 商店
- `data/shop_goods.json`（8货架组：{Id, GoodsGroupId, ShowItem}）。
- **购买**：候选=未售罄且钱够。优先级（官方baseline §10.2）：协奏需求音符 > 无折扣主控潜能 > 无折扣随机潜能 > 折扣音符 > 折扣主控 > 折扣随机。
- **补货（刷新）**：**100 币/次、每局≤2**（基础1次节点20902 + 节点30601再+1；SuperVita 53/53实测扣100，纠正社区50币假设）；钱≥100 且（最终层 或 钱>保留阈值默认500）；非最终层需开关。`[确认]`
- **入口决策**（DecideShopEntry）：最终层"花光"策略且 BuyFirst 且强化机可用且费用≤升级价格档(默认180)→先强化机；UpgradeFirst 且强化机可用→强化机；否则开店。
- **折扣叠加**：节点文本 vs Nebula 档位实现有出入 → 按 Nebula 档位，标 `[需验证]`。

### 5.4 强化机（StrengthenMachine）
- **基础费用数组**：`[120,180,240,320,400,600,800]`（第1..7次）。`[确认 Config.StrengthenMachineGoldConsume]`
- 科技节点10801=**整局首次免费**；节点30402=**每次−60**（另有30102−30低档）→ 实付序列 `0,60,120,180,260,340,540,740`。`[确认 已裁决 附录A#3]`
- **⚠️ 每进新商店 paidIndex 重置为 0**（仅整局第一次免费，免费次数不重置）；付费档 60/120/180/260/340/540/740 封顶。
  原"全局递增"理解有误——数值对、重置语义错。SuperVita 97/120 实测每店从60重启。详见 CALIBRATION §6.3。`[校准]`
- **强化+2 是隐藏计数保底** b_E(g,f)=min(3(f+1),10)/10（3/10→3/5→9/10→1，cap5），非独立30%；全候选5→6需贝叶斯后验。CALIBRATION §6.1/§6.2/§10。
- **Nebula 用线性近似，第4次起不符——以官方数组为准**。
- 解锁=科技节点7（UnlockStrengthenMachine）；幸运强化=节点8；强化强度=节点35。
- 作用：花钱提升潜能/音符等级（具体目标选择见客户端 StrengthMachineCtrl）。

### 5.5 命运卡（FateCard）
- `data/fate_cards.json`（234张：{Id, Name, Desc, Desc2, 效果...}）。
- **获取算法未导出**：`Config.FateCardDropBasicProb=0`、FateCardDropIncrementProb、FateCardDropCountMax 存在，
  但 Nebula 无实现。`[未找到]` → **建议假设**：仅科技/事件触发（EnterTowerGetFateCard16/DropExtraGetFateCard18/UnlockFateCard24）；获取分布待实测。
- 事件效果含 GetFateCard4 / ActivateFateCard12 / LossFateCard11 / RecycleFateCard15（§5.6）。
- 图鉴收集（StarTowerBookFateCard*）是局外奖励，非局内收益。

### 5.6 事件（Event）—— 全链已合并
- `data/events.json`（28事件，每事件含 Options[]，每选项含 Results[]，效果已映射枚举名）。
- **结构**：StarTowerEvent(28) → EventOptions(86, Id=事件×100+序) → EventResult(113, Id=选项×100+序)。
- **选项效果枚举**（`enums.starTowerOptionsEffect`，EventResult.Effect1/2/3）：
  ```
  GetStarCoin1 GetPotential3 GetFateCard4 ExpendStarCoin5 LossStarCoin6
  ExpendPotential9 LossPotential10 LossFateCard11 ActivateFateCard12 StrengthenPotential13
  RecoveryHP14 RecycleFateCard15 NoIssue16 GetRandomSubNodeSkill17 GetSpecificSubNodeSkill18 LossRandomSubNodeSkill19
  ```
  Parameter1/2/3 为效果参数（数量/Id/比例）。
- **选项标签**（EventOptionTag，已映射中文）：1保守/2标准/3激进/4正确/5普通潜能/6稀有潜能/7主控潜能/8援护潜能/9随机潜能/10随机音符/11-17各类音符/18辉光币。
- **事件类型**（starTowerEventType）：Treasure1/Strengthen2/Exchange3/Basics4。
- **问答事件**：正确项（标签4）必含，baseline 给 +1000000 分必选。
- **多结果概率**：部分文本写明 50/50 或 33×3，其余无 → 无文本者均分 `[推断]`。
  **事件105(650赌局)**：官方三抽保底 30%→65%→100% 中奖重置（平稳胜率51.41%），仅F5前出现；Tower-Research简化为单局边际50/99。events.json 10502 占位符按此填。CALIBRATION §9.5。
- **官方事件权重/层数条件**在服务器侧 EventOptionsRules → 建议均匀事件池（可扩到28）+ ≤4选项无放回 + 洗牌（Nebula）。`[需验证]`
- **Nebula 事件池仅13/28，选项效果硬编码 switch 与 EventResult 有出入**（103/10401 TODO、106未扣HP）→ 以 events.json 全链为准。
- NPC 好感事件：成功交互+100好感（Nebula值，跳过每周上限）；图鉴奖励见 StarTowerBookEventReward（局外）。

---

## 6. 队伍等级 / 经验 / 生存

### 6.1 队伍等级
- 上限 **20**（`data/team_exp.json` 20行）。`[确认]`
- 经验来源：每层结算（`data/floor_exp.json` 71行：{StarTowerId, Stage, NormalExp, EliteExp, BossExp, FinalBossExp}）。
- **精英经验**：官方大关2+ = 200；**Nebula 恒100（偏差）**。`[确认 已裁决]`
- 队伍等级提升 → 角色基础属性成长（战斗抽象的输入）。

### 6.2 战后恢复（重要裁决）
- 四个触发概率均=**100**（`Config.*RecoveryHPProb=100`），EffectId 全=989970。`[确认]`
- **精英战后**：100% **概率**触发，恢复 **50% HP + 50% 能量**（EffectValue.json:58286，989971 Param1="0.5"）。
  **不是"100%回血"**——100 是概率，0.5 是恢复比例。`[确认 已裁决 附录A#2]`
- 普通/Boss/最终Boss 恢复比例见 EffectValue（模拟器按表取值）。

### 6.3 HP / 能量
- 战斗抽象需维护 hp_ratio、energy；事件 RecoveryHP14 可回血；ExpendPotential/LossPotential 等可能扣资源。
- 复活次数：科技节点23（AddResurrectionCount）；`StarTowerReconnMaxCnt`（重连上限，非复活）。

---

## 7. 战斗层（建议抽象）

### 7.1 为什么抽象
- 伤害公式在 C#，**分区结构确认、乘法管线推断**，不可完全恢复。`[推断]`
- 完整复刻战斗成本极高且收益低（RL 主要学构筑）。**建议先抽象**。

### 7.2 重建的伤害管线（若需细化）`[推断]`
```
最终伤害 ≈ 基础伤害(技能系数×IntFloatPrecision×攻击力)
         × 克制/抗性修正(怪物 WeakEET/ResistEET + 攻方 Suppress)
         × 暴击/暴伤 × 防御减免 × 难度系数 × Buff修正
```
- **无全局元素克制环**；按怪物 WeakEET/ResistEET + 攻方 Suppress（MonsterValueTempleteAdjust）。
  FactionRelation 是阵营关系，不是元素环。`[确认 已裁决 附录A#9]`
- 系数用 `BattleThreshold` 表校验。技能系数 raw×1e-4（§3.1）。

### 7.3 推荐的代理模型 `[推断]`
```
win_rate / clear_time = f(build_score, team_level, monster_template_stats, difficulty_VD, hp_ratio)
```
- 怪物数据已备：`monster_templates.json`(19725, 含Hp/Atk/HitRate/AtkSpd/Toughness)、
  `monster_adjust.json`(2309)、`enemy_sets.json`(541)、`monster_born_groups.json`(129)、`monsters.json`(3628)。
- **难度→怪物等级映射**在 C# 未导出 → 用 FloorSet.MonsterLv 实测 + BornGroup 替换表。`[需验证]`
- 可用官方自动战斗结果采样拟合 f；或先用单调启发式（评分越高胜率越高）跑通构筑层 RL，再迭代。
- 角色战斗参数已备：`characters.json`(47, 含EET/Class/技能Id/能量参数/AttributeId)。

---

## 8. 纪录（Build）与评分

### 8.1 评分公式（完全已知，可直接做 reward shaping）`[确认 Nebula StarTowerBuild.calculateScore]`
```
score = Σ 潜能BuildScore（普通60×级，特殊180）
      + Σ 音符等级×15
      + Σ 激活协奏Score（120×级）
```
- Build 保存：charIds[3]、discIds[6]、potentials(id→level)、subNoteSkills、secondarySkills、name、lock、preference、score。
- 上限 **100** 条（StarTowerBuildNumberMax）；预设上限50；**评分≥5800 自动锁定**（StarTowerBuildAutoLockScore）；
  StarTowerFloorOfCreateBuild=1。`[确认]`
- `BuildPassiveSkillRarityScores="200,150,100,100,100"`（被动技能稀有度评分，语义 `[需验证]`）。

### 8.2 BuildRank 40 档（`data/build_rank.json`）
| 档 | MinGrade | 档 | MinGrade |
|---|---|---|---|
| L1 | 0 | L21 | 5800 |
| L2 | 200 | L31 | **9000** |
| L3 | 500 | L36 | **10650** |
| L4/L5 | 1000/1500 | L40 | **12000** |
| L6 | 2300 | L11 | 4000 |
| L7-L10 | 2640…3660(每+340) | L12-L20 | 4180…5620(每+180) |
| L22-L30 | 6120…8680(每+320) | L32-L40 | 9330…12000(每+330) |
- Rarity：L1-5=5 / L6-10=4 / L11-20=3 / L21-30=2 / L31-40=1。
- 社区"保31/36级"= 评分达 9000/10650（**不是队伍等级**，队伍等级上限20）。`[确认 已裁决 附录A#8]`

### 8.3 纪录复用
- 用 Build 的模式：ScoreBoss/InfinityTower/TravelerDuel/JointDrill/LevelsActivity（读同一份 Build）。
  各模式进度/评分/排行独立。**本包只建模 StarTower 产出 Build 的过程**。
- BuildGenerator（局外试用纪录生成）：v2.3.0 音符预算 `{0:80,...,5:80,6:90,7:100,8:100,9:100}`；
  主控潜能种类8/援护7。`[确认 Config]`

---

## 9. 局外科技树（Growth）

- `data/growth_nodes.json`（58节点）+ `growth_groups.json`（4组）+ `quests.json`（57任务）。
- **效果枚举**（`enums.towerGrowthEffect`，节点 Effect 字段，0..35）：
  ```
  ClientEffect0 ReRollPotential1 ReRollFateCard2 UnlockHighRiskRoom3 UnlockTowerSweep4
  ReRollShopGoods5 GetNewPotentialLvUp6 UnlockStrengthenMachine7 LuckyStrengthenMachine8
  StrengthenMachineFirstFree9 StrengthenMachineDiscount10 EnterTowerGetCoins11 DropExtraGetCoins12
  ShopGoodsIncrease13 ShopDiscountGoodsIncrease14 TowerExtraReward15 EnterTowerGetFateCard16
  FateCardDropPropUp17 DropExtraGetFateCard18 GetFateCardWeightUp19 TowerTicketProductionUp20
  TowerTicketLimitUp21 HighRiskRoomExtraDrop22 AddResurrectionCount23 UnlockFateCard24
  BOSSExtraGetRunes25 DiscExtraSubSlot26 DropExtraGetRunes27 EnterTowerGetRunes28 GetExtraRuneLevel29
  PotentialMaxLvUp30 RandomExtraEvent31 RemoveDropAssistantRunes32 ExtraGetPotentialLvUp33
  StrengthenPotentialLvUp34 StrengthStrengthMachine35
  ```
- 节点类型（towerGrowthNodeType）：Normal1/Core2。解锁有 PreNodes/组锁/世界等级前置。
- **全解锁路径固定（任务链），总计约4550点** → 模拟器作为**配置开关集合**（哪些节点已解锁），不必每局决策。`[确认]`
- **Nebula 科技解锁不查 PreNodes/组锁/世界等级（偏差）** → 模拟器应正确建模前置。
- 关键节点对局内的影响：1潜能刷新、7强化机解锁、9首次免费、10折扣−60、11/12金币、13/14商店货架/折扣、
  20/21票根产量/上限、23复活、26辅位+1、30潜能满级+、33/34潜能升级加成。

---

## 10. 官方自动决策基线（StarTowerAutoDecision.lua，1023行）

**纯 Lua 评分排序器，只管肉鸽节点选择（潜能/商店/事件/强化机），不管战斗内操作。可直接作 RL baseline + 动作合法性参考。**`[确认]`

### 10.1 框架
- ActionType：0None/1SelectPotential/2PotentialReroll/3OpenShop/4StrengthMachine/5ShopBuy/6ShopReroll/7EventSelect。
- FailReason：Disabled/InvalidParam/NoOption/NoMatchedTarget/TokenNotEnough/CoinNotEnough/RerollUnavailable。
- **候选分 = base分 + 优先级分**；优先级分 = 10000 − 规则位次（越靠前越高，取匹配到的最高，不叠加）。
- 特殊 base：预设PRESET=100000、倾向TENDENCY=50000、问答正确项=1000000、FALLBACK=1。
- 排序：分数降序 → 最小优先级位次 → 原始顺序；商店同分再比折扣组首次位次、折扣率升序。
- 每行动耗维塔token（DEFAULT_TOKEN_COST=1），延迟DEFAULT_DELAY=2。

### 10.2 各决策规则
- **潜能**（DecidePotential L479）：预设特殊强制选；bPresetOnly 时只从"推荐列表且当前级<推荐级"的 eligible 选。
  优先级：主控角色/援护1/援护2/图鉴未解锁/未获得的预设潜能/选项等级=2/选项等级=3/稀有潜能。
  最优分≤0 → 可刷新（开关+CanReRoll+无特殊+钱≥刷新价+钱>保留阈值）则 PotentialReroll，否则 FALLBACK 选第一个。
- **商店入口**（DecideShopEntry L621）：见 §5.3。
- **商店购买**（DecideShop L752）：见 §5.3。无可买→可刷新则 ShopReroll；最终层"花光"→先强化机否则 FALLBACK 买下。
- **事件**（DecideEvent L931）：Correct标签+1000000；倾向标签(保守/标准/激进)+50000；
  优先级映射：主控潜能/援护潜能/稀有潜能/普通潜能/协奏需求音符/随机音符/辉光币。最优≤0→FALLBACK 选第一个。

### 10.3 默认方案（PlayerStarTowerAutoPlanData.lua:420）
- 潜能{预设优先=true, 仅预设=false, 刷新=true, 刷新保留币=100}；
- 商店{购买优先, 升级价格档=180, 补货=true, 补货保留币=800, 最终层补货=true, 最终层花光=true}；
- 事件{标准倾向}。
- TowerVitaOption（14行）：升级价格档[0,60,120,180,260,340,540,740]；刷新币阈值步进100上限1000；排序列表每类最多5项。

---

## 11. RL 接口建议

### 11.1 推荐 Gymnasium 风格 API
```python
class StarTowerEnv(gym.Env):
    # observation_space: 由 §2 状态编码（建议 Dict：离散id用MultiDiscrete/Embedding，连续用Box）
    # action_space: Discrete 或 MultiDiscrete，按当前 room_type 动态掩码（合法动作见 §2/§3-5）
    def reset(self, *, seed=None, options=None):
        # options: tower_id, difficulty_VD, tech_unlocked(set), discs[6], chars[3], combat_model
        ...
    def step(self, action):
        # 推进房间状态机；战斗房用代理模型(§7.3)结算 win/lose/hp/time
        # reward: 见 §11.3
        # terminated: 通关(生成Build) 或 失败(HP耗尽/复活用尽)
        # truncated: 层数上限
        ...
```
- **动作掩码**至关重要：非法动作（刷新含特殊、买售罄、超补货次数、满级潜能）必须 mask 掉。
- **并行**：构筑层无实时性，建议向量化环境（数千局并行）；战斗代理模型可批量推理。

### 11.2 奖励设计
- **终局奖励** = Build 评分（§8.1，完全已知）+ 票根/首通奖励。
- **稠密代理（reward shaping）** = 每次决策的评分增量：潜能+60/级（特殊+180）、音符+15/级、协奏+120/级；
  加生存项（HP）与金币效率项。评分公式已知 → shaping 不会引入偏差（potential-based shaping 保最优策略不变）。
- **局外**：科技全解锁路径固定（配置开关）；票根周上限影响重复跑图收益期望。

### 11.3 课程与评估
- 先用低难度 VD + 全科技解锁跑通；再逐步开放难度/科技约束。
- 评估指标：平均 Build 评分、BuildRank≥31 比例、通关率、票根效率。
- baseline 对比：官方 AutoDecision（§10）的期望评分。

---

## 12. 未知项与建议假设（模拟器必须显式标注）

| 未知 | 现状 | 建议假设 |
|---|---|---|
| C# 伤害公式内部 | 分区结构确认，乘法管线推断 | 用 §7.2 重建管线；系数用 BattleThreshold 校验 |
| 难度→怪物等级映射 | C# 内，未导出 | 用 FloorSet.MonsterLv 实测 + BornGroup 替换表 |
| 官方事件权重/层数条件 | EventOptionsRules 服务器侧 | 均匀事件池(可扩到28)+≤4选项无放回+洗牌(Nebula) |
| 多结果事件概率 | 部分文本写明(50/50、33×3)，其余无 | 无文本者均分[推断] |
| 音符生成加权 | Probe8000/WeightArea 参数存在，算法未导出 | 均匀随机Id(Nebula)，或按 WeightArea 敏感性分析 |
| 命运卡获取算法 | Config 掉率=0，Nebula 无实现 | 仅科技/事件触发；获取分布[未找到] |
| Boss 限时秒值 | StarTowerLimitReward 表缺失 | 暂不限时或参数化 |
| 特殊模式评分权重 | StarTowerSpMode 布尔开关，C# 算法 | 暂不建模特殊模式 |
| 商店折扣叠加 | 节点文本 vs Nebula 档位有出入 | 按 Nebula 档位，标[需验证] |
| 音符基础掉落概率 | Nebula 基础1.0(必掉)，官方可能更低 | 按 Nebula 必掉；低难度科技加成无效化 |
| 补货次数上限 | 客户端≤2 | [需验证] 实测确认 |

---

## 13. Nebula 参考实现（直接用前必读）

`ref/Nebula/src/main/java/emu/nebula/game/tower/`：
- `StarTowerGame.java`/`StarTowerManager.java`/`GameConstants.java`/`StarTowerModifiers.java`：状态机/经济/掉落骨架。
- `cases/StarTower*Case.java`：各房间逻辑（BattleCase 含首pick必特殊）。
- `room/StarTower*Room.java`：房间。
- `build/StarTowerBuild.java`：评分公式（calculateScore）。
- `data/resources/SecondarySkillDef.java`：协奏激活（calculateSecondarySkills）；`DiscDef.java`：秘纹字段。

### 13.1 Nebula 已知偏差清单（11处，不要照抄）
1. 强化机费用线性近似（官方数组为准，§5.4）；
2. 初始金币漏基础200（§5.1）；
3. 精英经验恒100（官方大关2+=200，§6.1）；
4. 判新潜能 bug（getItemCount==0 恒真）；
5. 科技解锁不查 PreNodes/组锁/世界等级（§9）；
6. 节点触发次数上限、音符生成加权、命运卡算法未实现；
7. 刮刮乐10802 实现+30（描述+50）；
8. 事件池仅13/28、选项效果硬编码 switch 与 EventResult 有出入（103/10401 TODO、106未扣HP）；
9. 地图生成不做（接收客户端 MapId）；
10. 票根周上限简化为基础2000（官方=WorldClass.RewardLimit+科技）；
11. 好感+100 跳过每周上限。

---

## 14. 验证清单（模拟器实现后逐条对账）

- [ ] 初始金币=基础200+科技(满科技校准400)；强化机实付序列=0,60,120,180,260,340,540,740，**每进新商店重置、仅整局首次免费**（CALIBRATION §3/§6.3）。
- [ ] 第1层首pick & 每Boss后首pick=特殊潜能；其余≈12.5%；每角色特殊≤2；特殊不可刷新。
- [ ] 评分公式：普通潜能60×级、特殊180、音符15×级、协奏120×级；BuildRank L31=9000/L36=10650/L40=12000。
- [ ] 协奏激活：仅主位秘纹(槽0-2)的 SecondarySkillGroupId1/2，取最高达标级（NeedSubNoteSkills 全满足）。
- [ ] 精英战后=100%概率恢复50%HP+50%能量（不是100%回血）。
- [ ] 精英经验大关2+=200；队伍等级上限20。
- [ ] 票根每周一0点重置（不是每日）。
- [ ] 技能系数 raw×1e-4（540000→54%）。
- [ ] 事件链效果与 events.json 全链一致（28事件，非Nebula的13）。
- [ ] 科技解锁正确检查 PreNodes/组锁/世界等级。
- [ ] 实机对账（CALIBRATION §13）：f5/f12/f19/f20金币、final_score均值~9462、rainbow≥9000率~82%、650胜率~47-51%、音符总数~190 落在区间内。

---

## 附录 A：来源冲突裁决记录（lead 核对，已并入上文）

| # | 冲突 | 裁决 | 证据 |
|---|---|---|---|
| 1 | 技能系数 540000=540%/5400%？ | **54%**（×1e-4 后加%） | ss-lua/Lua/utils.lua:1056 |
| 2 | 精英战后"100%回血" vs "50%血/能量" | **100%概率触发50%血+能量**（EffectRate=100是概率；989971 Param1="0.5"） | EffectValue.json:58286；Config.json:58-121 |
| 3 | 强化机"0→60→120→180→260→340" | **基础数组120,180,240,320,400,600,800**；0/60/...=首次免费(10801)+折扣−60(30402)后实付 | Config.json:62-65；StarTowerFastBattleOptionCtrl.lua:151-166；Nebula StrengthenMachineCase.java:34 |
| 4 | 第1层首pick"必rare" | **必特殊潜能**（Nebula方法名rare=客户端特殊）；Boss后首pick同；其余12.5% | Nebula StarTowerBattleCase.java:83-95 |
| 5 | 票根"日0点清零" | **每周一0点重置**（nWeek==1）；上限=WorldClass.RewardLimit+科技 | PlayerStarTowerData.lua:824-831,745-775 |
| 6 | 协奏="同色音符"？ | **特定音符种类组合达标**（2-3种，阈值每级+15/种），仅主位秘纹 | SecondarySkill.json；Nebula SecondarySkillDef.calculateSecondarySkills |
| 7 | AssistAttribute=援护折算比例？ | **2行推荐配队模板**；援护用自身全属性无折算 | AssistAttribute.json；StarTowerLevelData.lua:1191 |
| 8 | "31/36级"=队伍等级？ | **BuildRank评分档**（L31=9000/L36=10650）；队伍等级上限20 | StarTowerBuildRank.json；StarTowerTeamExp.json |
| 9 | 元素克制环？ | **无全局克制环**；按怪物WeakEET/ResistEET+攻方Suppress | MonsterValueTempleteAdjust.json |
| 10 | 电梯券=局内跳层？ | **星梯搭乘票=整局速通入场券**（每次2张，Item30） | BuildGeneratorConsumeItem="30,2"；节点10301文本 |
| 11 | 秘纹主/辅位=Id前缀3xxx/4xxx？ | **由SecondarySkillGroupId1>0区分**；Disc Id全以2开头；3xxx/4xxx是协奏组/音符组前缀 | Disc.json；DiscData.lua:79-85 |

## 附录 B：来源文件索引（ref\ 下，供深挖）

| 主题 | 文件 |
|---|---|
| 塔/层序/地图 | StellaSoraData\CN\bin\{StarTower,StarTowerGroup,StarTowerSpMode,StarTowerStage,StarTowerCombo,StarTowerFloorSet,StarTowerFloor,StarTowerMap,StarTowerScenePrefab,StarTowerMapMaxNumPerStage}.json |
| 成长/经济 | ...\bin\{Potential,CharPotential,PotentialPreset,SubNoteSkill,SubNoteSkillDropGroup,SubNoteSkillPromoteGroup,SecondarySkill,Disc,DiscExtraAttribute,FateCard,StarTowerTeamExp,StarTowerFloorExp,StarTowerDropItem,StarTowerShopGoods,StarTowerGrowthGroup,StarTowerGrowthNode,StarTowerQuest,StarTowerBuildRank,StarTowerBuild,Config}.json |
| 战斗/数值 | ...\bin\{Attribute,AttributeLimit,AttributeSetLimit,HitDamage,Skill,Buff,BuffValue,Effect,EffectValue,Shield,ShieldValue,Character,CharacterUpgrade,CharacterAdvance,Talent,Monster,MonsterValueTemplete,MonsterValueTempleteAdjust,StarTowerMonsterBornGroup,StarTowerEnemySet,StarTowerMonsterSpAttr,FloorBuff,BattleThreshold}.json |
| 事件 | ...\bin\{StarTowerEvent,EventOptions,EventResult,EventOptionsRules,StarTowerNPC,StarTowerBookEventReward,StarTowerBookFateCard*}.json |
| 客户端核心 | ss-lua\Lua\Game\Adventure\StarTower\{StarTowerAutoDecision,StarTowerLevelData,StarTowerRoom\BaseRoom,StarTowerRoom\BattleRoom,StarTowerRoom\EventRoom,StarTowerSettingGate}.lua；Lua\GameCore\Data\DataClass\{PlayerStarTowerData,PlayerStarTowerAutoPlanData,StarTowerSweepData,DiscData}.lua；Lua\Game\UI\StarTower\{Potential\PotentialSelectCtrl,Note\NoteSelectCtrl,StarTowerShop\StarTowerShopCtrl,StarTowerFastBattle\StarTowerFastBattleOptionCtrl}.lua；Lua\utils.lua；Lua\GameCore\Common\AttrConfig.lua；Lua\GameCore\Data\ConfigData.lua |
| 枚举 | ss-lua\Lua\Game\CodeGen\GAME_ENUM_DEFINE.lua（已提取到 data/enums.json） |
| 服务端模拟器 | Nebula\src\main\java\emu\nebula\game\tower\{StarTowerGame,StarTowerManager,GameConstants,StarTowerModifiers}.java、cases\StarTower*Case.java、room\StarTower*Room.java、build\StarTowerBuild.java、data\resources\{SecondarySkillDef,DiscDef}.java |
| 中文文本 | StellaSoraData\CN\language\zh_CN\*.json（已合并进各表） |

> 完整人类可读拆解（含其他模式概览）见 `docs\星塔旅人_爬塔机制拆解.md`；本 SPEC 是其「仅星塔+RL导向」的自包含子集。
