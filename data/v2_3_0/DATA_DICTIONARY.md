# 数据字典 DATA_DICTIONARY（tower_sim_kit/data/）

> 33 个 JSON。除 `meta.json`/`enums.json`/`_manifest.json`/`config.json` 外，均为**数组**（每元素=一行配置）。
> 所有中文文本已从 `CN/language/zh_CN/*.json`（60692 键）合并解析；JSON 字符串字段已解析为对象/数组。
> 字段为**并集**（不同行字段可能不同，缺失即该行无此属性）。源表名见每节。
> 富文本说明：`Desc/BriefDesc` 含游戏富文本标记——`&ParamN&`=引用同表 ParamN 字段；`<color=#...>...</color>`=颜色；
> `##名称#id#`=内部链接（印记/术语）；`\u000b`=换行。模拟器可剥离标记取纯文本，或保留供展示。

---

## 顶层文件

### meta.json（对象）
包元数据：`data_version`(v2.3.0)、`source`(三仓库commit)、`precision_constants`(IntFloatPrecision=1e-4)、
`gameplay_constants`(22条带来源/置信度的关键常量)、`room_type_map`、`decision_points`(10个决策点)、
`key_enums`、`unknowns_and_assumptions`(10条)、`nebula_known_bugs`(11条)、`config_constants`(=config.json)。
**实现者先读这个。**

### enums.json（对象：枚举名 → {名称:值}）
从 `GAME_ENUM_DEFINE.lua` 提取的 23 个枚举。关键：
- `elementType`：WE1水 FE2火 SE3土 AE4风 LE5光 DE6暗 NONE7全 INHERIT0
- `BranchType`：Master1 Assist2 Common3（潜能分支）
- `charPotentialType`：Special1 Basics2
- `starTowerEventType`：Treasure1 Strengthen2 Exchange3 Basics4
- `starTowerOptionsEffect`：事件效果码（GetStarCoin1…LossRandomSubNodeSkill19）
- `towerGrowthEffect`：科技效果码 0..35（ReRollPotential1…StrengthStrengthMachine35）
- `towerGrowthNodeType`：Normal1 Core2
- `towerEventResType`：Common0 FateCard1 SubNoteSkill2 Potential3
- `effectAttributeType`(97项)/`effectType`(57项)：潜能/_buff 效果属性与类型（解读 Param 字符串用）
- `potentialBuild`/`potentialIType`/`potentialCornerType`/`potentialDropType`/`MainOrSupport`/`perkSlot`/`charperkType`/`damageType`/`skillType`/`monsterEpicType`/`itemRarity`/`attributeType`/`attributeSizeType`

### config.json（对象：键 → 解析后的值，67键）
Config 表的爬塔相关子集，**已扁平化为 {键:值}**（逗号数字串→数组，数字串→int/float，JSON串→对象）。关键：
- `StarTowerInitialCornNumber`=200（初始金币）
- `StrengthenMachineGoldConsume`=[120,180,240,320,400,600,800]
- `StarTowerBuildAutoLockScore`=5800；`StarTowerBuildNumberMax`=100；`StarTowerFloorOfCreateBuild`=1
- `SubNotePrimaryDropProbe`=8000；`SubNotePrimaryWeightArea`/`SubNoteSecondaryWeightArea`（音符加权，算法未导出）
- `StarTowerDiscExtraSubSlotCount`=1
- `EliteBattleRoomAppearRecoveryHPProb`/`EndOfEliteBattleRecoveryHPEffectId`=989970（战后恢复，四Prob均100）
- `FateCardDropBasicProb`=0（命运卡掉率，算法未导出）
- `BuildGeneratorDifficultyToNoteCount`={0:80..5:80,6:90,7:100,8:100,9:100}（v2.3.0新值）
- `HighRiskRoomWeightList`/`HighRiskRoomAppearMinFloor`（高风险房权重/最小层）
- `TowerVitaOptionMax`=5；`TowerVitaEachActionConsumedEnergy`（维塔token）

### _manifest.json（对象：文件名 → 行数）
30 个数据表的行数清单，用于完整性校验。

---

## 1. 塔 / 层序骨架

### towers.json [25]（源 StarTower）
每座塔。字段：`Id`(百位=组,个位=难度序; 102-109/202-209/302-309/401), `Name, Desc, GroupId,
PreConditions`(已解析,进入前置), `Difficulty, ValueDifficulty`(VD难度), `Recommend, CurrencyId,
StageGroupIds[]`(大关组), `FloorNum[]`(每大关层数), `TeamExpGroupId`(→team_exp), `SubNoteSkillDropGroupId`(→sub_note_drop_groups),
`FirstAward`(已解析,首通奖), `EET[]`(推荐属性), `NotEET[]`(不推荐), `Episode, RewardPreview,
ShopNpc/StandShopNpc/UpgradeNpc/ResqueNpc/DangerNpc/HorrorNpc`(各类NPC), `DangerEndEvent/HorrorEndEvent, DestructibleObjectType`。

### tower_groups.json [4]（源 StarTowerGroup）
`Id, Name, EET, Episode, CoverImage, Sort, GroupTheme`。4 个塔组。

### stages.json [475]（源 StarTowerStage）
大关-层骨架。`Id, Stage`(大关号), `GroupId, Floor`(层号), `GuaranteedMapId, GuaranteedMonsterPlanId`。
**战斗房无 RoomType 字段（缺省0=战斗）**；房间类型由地图+客户端决定。

### combos.json [26]（源 StarTowerCombo）
`Id, BattleLvs[]`。把 FloorSet 串成每塔的层序推进序列。

### floorsets.json [307]（源 StarTowerFloorSet）
`Id, BattleLvs, Stage, MapID, FloorID, MonsterLv`(怪物等级), `ThemeSkillLv, Weight`(出现权重)。

### floors.json [69]（源 StarTowerFloor）
`Id, CommonGameplayType`(玩法类型), `CommonMonsterSet`(已解析,怪物组), `LimitTime`(限时,可能缺),
`DropObjectGroupId, DropObjectRate, DropMaxNum`(掉落物)。

---

## 2. 潜能

### potentials.json [1365]（源 Potential）
字段并集：`Id, CharId`(所属角色), `Build`(potentialBuild1/2/3), `BranchType`(Master1/Assist2/Common3),
`MaxLevel`(普通9), `BuildScore`(普通60×级,特殊180), `ScoreGroupId, EffectGroupId, EffectId1, EffectId2,
GameBookId`(图鉴), `Corner`(potentialCornerType), `IsEffective, PotentialTag1, SpBg, SpFace,
BriefDesc, Desc`(富文本), `Param1..Param10`(效果参数,最多10个)。
- 效果字符串形如 `"Effect,LevelUp,10350501,EffectTypeParam1,HdPct"`：引用 EffectValue/BuffValue + effectAttributeType 枚举；
  系数 raw×1e-4=真实比例（540000→54%）。

### char_potentials.json [47]（源 CharPotential）
每角色潜能池。`Id`(=角色Id), `MasterSpecificPotentialIds[]`(主控**特殊**潜能), `AssistSpecificPotentialIds[]`(援护特殊),
`CommonPotentialIds[]`(通用), `MasterNormalPotentialIds[]`(主控普通), `AssistNormalPotentialIds[]`(援护普通)。
**Specific=特殊潜能**（每角色≤2、不可刷新、首pick必出）；Normal=普通。含新角色166。

---

## 3. 音符 / 协奏 / 秘纹

### sub_note_skills.json [13]（源 SubNoteSkill）
13 种基础音符。`Id, Scores`(评分), `EffectId, Name, Icon, BriefDesc, Desc, Param1, Param2`。

### sub_note_drop_groups.json [34]（源 SubNoteSkillDropGroup）
`Id, GroupId, SubNoteSkillId`。音符掉落组（塔 SubNoteSkillDropGroupId 引用）。

### disc_promote_groups.json [1098]（源 SubNoteSkillPromoteGroup）
`Id, GroupId, SubNoteSkills`。音符晋升组。

### secondary_skills.json [871]（源 SecondarySkill）
协奏。普通行字段：`Id`(=GroupId×100+Level), `GroupId`(5位组号), `Level`(1-5),
`NeedSubNoteSkills`(已解析 {note_id:需求数量}), `Score`(120×级), `EffectId[]`, `Name, Icon, IconBg, Desc, Param1..Param4`。
**特殊行 Id=9001**（空协奏）无 GroupId/Level/EffectId/Param。175组×5级+9001。
激活算法见 SPEC §4.3。

### discs.json [116]（源 Disc）
秘纹。字段并集：`Id`(全以2开头), `EET, Tags[], Visible, Available, DiscBg, StrengthenGroupId,
AttrBaseGroupId, AttrExtraGroupId, PromoteGroupId, TransformItemId, MaxStarTransformItem, ReadReward, AVGReadReward,
MainSkillGroupId`(→_MainSkill表,秘纹主技能), `SecondarySkillGroupId1, SecondarySkillGroupId2`(→协奏组,**仅主位有**),
`SubNoteSkillGroupId`(→音符来源组), `SkillScript, CYOSort`。
**主/辅位由 SecondarySkillGroupId1>0 区分**（不是Id前缀）。6槽:0-2主位/3-5辅位。

---

## 4. 事件

### events.json [28]（源 StarTowerEvent + EventOptions + EventResult 合并）
每事件：`Id, OptionsRulesId, Desc`(分类文本如"交易-潜能"), `EventType`(starTowerEventType),
`GuaranteedMapId, RelatedNPCs, Name, Options[]`。
每选项（源 EventOptions, Id=事件×100+序）：`Id, DescText, EventOptionTag[], Tags[{id,name}]`(已映射中文标签), `Results[]`。
每结果（源 EventResult, Id=选项×100+序）：`Id, Effect1/2/3:{type,name,params}`（name=starTowerOptionsEffect枚举名,
params=Parameter1/2/3）。**全链已合并，28事件完整（非Nebula的13）**。

---

## 5. 局外科技 / 任务

### growth_nodes.json [58]（源 StarTowerGrowthNode）
字段并集：`Id, NodeId, Group`(→growth_groups), `Name, IsServer, IsClient, Type`(towerGrowthNodeType),
`Color, PreNodes[]`(前置节点), `EffectClient`(**科技效果码=towerGrowthEffect枚举**,如10801=9首次免费),
`Clientlvl, ClientParams, Priority, Icon, Position[x,y], Desc, ItemId1, ItemQty1`(解锁消耗)。
例：10801 EffectClient=9(StrengthenMachineFirstFree), PreNodes=[10701], ItemId1=51/Qty1=30。

### growth_groups.json [4]（源 StarTowerGrowthGroup）
`Id, WorldClass`(世界等级前置), `Name`。

### quests.json [57]（源 StarTowerQuest）
`Id, Title, TowerQuestType, Reward1, RewardQty1, Reward2, RewardQty2`。科技解锁任务链。

---

## 6. 经验 / 评分 / 商店

### team_exp.json [20]（源 StarTowerTeamExp）
`Id, GroupId, Level`。队伍等级上限20。

### floor_exp.json [71]（源 StarTowerFloorExp）
`Id, StarTowerId, Stage, NormalExp, EliteExp, BossExp, FinalBossExp`。
**精英经验大关2+=200（Nebula恒100是偏差）**。

### build_rank.json [40]（源 StarTowerBuildRank）
`Id, Rarity`(L1-5=5/L6-10=4/L11-20=3/L21-30=2/L31-40=1), `AttrBaseGroupId`(全900), `Level`(=MinGrade评分阈值),
`Desc, Param1, Param2`(属性预览)。L31=9000/L36=10650/L40=12000。

### shop_goods.json [8]（源 StarTowerShopGoods）
`Id, GoodsGroupId, ShowItem`。8 货架组。

---

## 7. 角色 / 命运卡

### characters.json [47]（源 Character，裁剪战斗关键字段）
`Id, Name, Grade, Faction, EET, Class, CharacterAttackType, Weight, AtkSpd, EnergyConvRatio, EnergyEfficiency,
ChargingRate, EnergyConsume, SwitchCD, NormalAtkId, SkillId, SpecialSkillId, UltimateId, AssistSkillId, TalentSkillId,
GemSlots, AttributeId, Available, MovType`。含新角色166小禾（圣夜）EET4/Class1。

### fate_cards.json [234]（源 FateCard）
`Id, Name, Desc, Desc2, IsTower, IsVampire, ActiveNumber, Duration, ActiveRoomTypes, ActiveAction, MethodMode,
ClientEffect, Count, Param1, Param9`。IsTower=星塔可用。获取算法未导出（SPEC §5.5）。

---

## 8. 怪物（战斗抽象 / 胜率模型）

### monster_born_groups.json [129]（源 StarTowerMonsterBornGroup）
`GroupId, MonsterId, Difficulty, MinFloor, MaxFloor`。按难度/层范围的怪物替换表。

### enemy_sets.json [541]（源 StarTowerEnemySet）
`SetId, WaveNum, MaxNum, MaxNumPerWave, MonsterId, RefInterval`。波次刷怪配置。

### monsters.json [3628]（源 Monster，裁剪）
`Id, EpicLv, Templete`(→monster_templates), `Faction, Weight, MovType, Name`。

### monster_templates.json [19725]（源 MonsterValueTemplete，裁剪战斗统计）
`Id, Lv, Hp, Atk, HitRate, AtkSpd, Toughness`。怪物数值模板（按等级）。

### monster_adjust.json [2309]（源 MonsterValueTempleteAdjust）
`Id, TemplateId, EET, ResistEET`。怪物属性/抗性调整（克制修正用，无全局元素环）。

### attribute_limits.json [54]（源 AttributeLimit）
`Id, Lower, Upper, LowerPre, UpperPre, IsLimitedPre`。属性上下限。

---

## 表间关系（join 图）
```
towers.GroupId → tower_groups.Id
towers.StageGroupIds → stages.GroupId ; stages.Floor → floors / floorsets
towers.TeamExpGroupId → team_exp.GroupId ; towers.SubNoteSkillDropGroupId → sub_note_drop_groups.GroupId
floorsets.FloorID → floors.Id ; floorsets.MapID → (地图,未导出)
combos.BattleLvs → floorsets.BattleLvs
char_potentials.Id → characters.Id ; *PotentialIds → potentials.Id
potentials.CharId → characters.Id ; potentials.EffectGroupId/EffectId → (EffectValue/BuffValue,未含)
secondary_skills.GroupId ← discs.SecondarySkillGroupId1/2 ; NeedSubNoteSkills → sub_note_skills.Id
discs.SubNoteSkillGroupId → sub_note_drop_groups / disc_promote_groups
discs.MainSkillGroupId → (_MainSkill表,未含)
events.Options.Results.Effect → enums.starTowerOptionsEffect
growth_nodes.Group → growth_groups.Id ; PreNodes → growth_nodes.Id ; EffectClient → enums.towerGrowthEffect
monsters.Templete → monster_templates.Id ; monster_adjust.TemplateId → monster_templates.Id
enemy_sets.MonsterId / monster_born_groups.MonsterId → monsters.Id
build_rank.Level = 评分阈值（score公式见 SPEC §8.1）
```

## 未包含的表（如需深挖见 ref/StellaSoraData/CN/bin）
`_MainSkill`（秘纹主技能）、`Effect/EffectValue/Buff/BuffValue/Skill/HitDamage/Shield/ShieldValue`（战斗效果细节）、
`Attribute/AttributeSetLimit`（属性定义）、`StarTowerMap/StarTowerScenePrefab`（地图）、`EventOptionsRules`（事件权重,服务器侧）、
`StarTowerSpMode/StarTowerLimitReward`（特殊模式/限时,缺失）、`CharacterUpgrade/CharacterAdvance/Talent`（角色养成）。
这些主要服务战斗层精细复刻；构筑层 RL 用本包已足够。