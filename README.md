# 星塔旅人自動爬塔助手 · 維維塔（Vitty 台服測試版）

本分支基於 [aerofrix/StellaSora-Vitty](https://github.com/aerofrix/StellaSora-Vitty) 的 `d597304`。桌面版預設使用台服繁體中文、`StellaSora.exe` 與台服事件規則。已驗證離線畫面辨識，尚未完成台服整局實測。下方原版說明的實測成績、下載連結與執行檔名稱僅供對照。

## 台服快速開始

1. 使用 Windows PC 台服，將遊戲語言設為繁體中文，調成 16:9 視窗。請先解鎖 D8 並點滿研究計畫。
2. 開啟可攜版資料夾內的 `Vitty.exe`，確認第 1 步偵測到遊戲。若同時使用其他區服，請只保留台服視窗。
3. 貼上遊戲匯出的潛能預設碼，核對主控、援護、編隊與祕紋。停在遊戲主畫面，先試 1 局。按 F10 可隨時停止。自動化可能違反遊戲規範，請自行評估帳號風險。

### 從原始碼執行

使用 Python 3.12，在專案根目錄開啟 PowerShell。

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[gui,mcp,build]" pytest
.venv\Scripts\python scripts/cli_entry.py --self-check
.venv\Scripts\python scripts/launcher_entry.py
```

CLI 的自我檢查、預設碼解析與實際執行都讀取 `config/default_d8.toml` 裡的 `[maa].lang`。若要使用陸服 CLI，請在自訂設定檔改成 `"cn"` 並透過 `--config` 指定。桌面版固定使用台服。

如有本機的獨立版歷史截圖，可將環境變數 `VITTY_TW_FRAMES` 指向 `artifacts\tower-v2`，再執行 `.venv\Scripts\python -m pytest tests/test_tw_frames.py`。測試只讀取截圖，檢查商店、潛能及事件選項畫面的辨識節點，不會操作遊戲。

---

## 原版說明

> 基于进程内 `MaaFramework v6` 与 **多目标后验价值网络（ValueNet）+ 广义 877 封池决策核心** 的《星塔旅人》D8 全自动爬塔助手。  
> 推理期**零 PyTorch 依赖**（纯 `numpy` 毫秒级推理，模型权重仅 190KB），提供 **Win11 极简桌面端**、**标准 MCP Server 模块**（供其他自动化项目调用）与 **完整 CLI**。

---

## 先说清楚：能做什么 / 不能做什么 / 已知问题

为了避免浪费你的时间，请先看清本项目的能力边界：

### ✅ 能做什么
- **D8 全属性零样本高上限全自动爬塔**：
  - 500 局 8 队标准 CRN 离线基准宏平均：**`9211.3 分 / 彩录率 75.8% / 核心全开率 31.6% / 协奏 8.69`**；
  - 20 支全随机未见队伍 + 混色秘纹盲测相对纯白盒 **20/20 全胜**（均分 `+217.1` / 彩录率 `+19.5%`）；
  - 全属性 11 局实机验收零崩溃、改档总均分 **`9442`**。
- **不挑秘纹，一切以游戏为准**：只需粘贴游戏内导出的潜能预设码，开打前自动 OCR 识别你当前实际装备的主秘纹与音符，按主控旅人属性自动进入对应属性塔。
- **实用防呆机制**：
  - 编队槽位与预设旅人不符 → 立即安全停机并提示，绝不静默错刷；
  - 650 赌局未中自动早退重开（可选开关）；
  - 100 条纪录满库弹窗 → 0.5 秒内自动安全停机提醒清理，防止白打无法保存；
  - 误触「自动编队」替换秘纹弹窗 → 自动点「取消」保护原秘纹；
  - 随时按 **`F10`** 安全急停，进塔有真实进度时支持智能断点续行；
  - 桌面端内置 **「一键调为 16:9」**（适配 16:10 / 21:9 屏幕）与 **「运行时静音」**（系统音量合成器级静音游戏，停止自动恢复）。
- **极简 Win11 桌面端 + 标准 MCP 模块 + CLI**：其他开发者做日常/体力/抽卡等功能时，可通过标准 MCP 协议直接把本项目作为爬塔子模块接入。

### ❌ 不能做什么
- **不做爬塔之外的任何功能**（不做日常、清体力、抽卡、剧情、派遣等；如需整合多功能套件，欢迎用内置 MCP 模块调用）。
- **不支持难度 8（D8）以下，或「研究计划」未点满的账号**（策略与商店/音符模型全部基于满研究 D8 校准）。
- **不支持手机、安卓模拟器、macOS、Linux**（仅支持 Windows PC 客户端 `xtlr.exe`）。

### ⚠️ 已知局限与可能存在的问题（请务必阅读）
1. **分辨率与 16:10 屏幕适配**：代码校验 16:9 比例并缩放到 `1280×720` 逻辑空间；目前在 **`1920×1080`**（全量实机）与 **`1600×900`**（实机完整通关）窗口化下充分实测。若你的屏幕是 16:10（如 `1920×1200` / `2560×1600`）且游戏内只有 16:10 分辨率，点击界面第 1 步自动出现的 **「一键调为 16:9」** 按钮即可自动调整游戏窗口。
2. **管理员权限、后台静音与鼠标占用**：若游戏 `xtlr.exe` 以管理员身份运行，本软件也必须以管理员身份运行（界面第 1 步会自动检测并提供「以管理员重启」按钮）；因 Unity 收到点击会唤醒焦点导致游戏内「后台静音」失效，推荐开启界面第 3 步的 **「运行时静音」** 开关（系统级静音游戏，结束自动恢复）；挂机期间请**不要频繁移动鼠标或点其他窗口抢焦点**。
3. **游戏版本更新**：游戏实装新旅人/新秘纹后，需等待底表 `tower8_trekker_catalog.json` 同步更新（遇到未收录角色会明确报错，不会瞎跑）。
4. **实验性功能未放进 GUI**：CLI 里的 `--auto-decompose`（自动淘汰分解防满库）尚未完成 20F 实机长跑验收，为防误删纪录暂未放入桌面端界面。
5. **合规与风险提示**：任何自动化脚本均可能违反游戏服务条款，本项目仅供个人学习与自动化研究使用，请自行评估风险。

---

## 快速上手（普通玩家 4 步）

> **使用前提**：必须已解锁 **难度 8（D8）星塔**，且 **「研究计划」全部点满**。

1. **下载运行**：在 [Releases](../../releases) 下载便携版 `.zip` 解压，双击 **`Vitty.exe`**（若游戏是管理员启动，请右键「以管理员身份运行」或点界面提示的一键提权）。
2. **准备预设与游戏界面**：
   - 在游戏内复制需要刷的潜能预设码，粘贴到程序 **「第2步」**；
   - 在游戏内对应编队选好同一套预设并调好秘纹，停留在 **游戏主界面**（或任意带左上角「返回主页」图标的常规界面，先关闭公告弹窗）。
3. **选编队与局数**：在程序点选对应编队号（`编队 1~6`）、局数及开关（如 `650 未中重开`）。
4. **开始爬塔**：确认 **「第1步」** 绿灯后点击 **「开始爬塔」**（运行中可点右上角「切回悬浮窗」缩成顶部小胶囊，随时按 **`F10`** 安全停止）。

---

## 作为 MCP 模块接入其他项目 / Agent

本项目内置标准 Model Context Protocol（`stdio` 异步任务模型 + 单实例窗口锁 + 启动前权限防呆），欢迎其他《星塔旅人》自动化项目直接调用。

### 1. MCP 客户端配置（Antigravity / Cursor / Claude Desktop）

**免装 Python（使用便携版 `Vitty-CLI.exe`）：**
```json
{
  "mcpServers": {
    "vitty": {
      "command": "C:/path/to/Vitty/Vitty-CLI.exe",
      "args": ["--mcp"]
    }
  }
}
```

**源码方式：**
```json
{
  "mcpServers": {
    "vitty": {
      "command": "python",
      "args": ["-m", "stellasora_vita.mcp_server"],
      "cwd": "C:/path/to/StellaSora-Vitty"
    }
  }
}
```

### 2. Python 外部项目调用示例
仓库内置可直接运行的外部客户端联调示例：[examples/mcp_client_demo.py](examples/mcp_client_demo.py)：
```powershell
python examples/mcp_client_demo.py
# 或直接连接打包后的便携版 exe：
python examples/mcp_client_demo.py --exe release/dist/Vitty/Vitty-CLI.exe
```

### 3. 暴露的 MCP 工具

| 工具名 | 说明 |
| :--- | :--- |
| `check_environment` | 检测 `xtlr.exe` 窗口、16:9 比例、管理员权限匹配、ValueNet 权重与本地断点快照 |
| `decode_preset` | 解析游戏内潜能预设码，返回 3 名旅人、目标潜能、属性与目标属性塔 |
| `start_tower_run` | 异步启动爬塔并立即返回 `job_id`（启动前强制校验环境与权限；支持 `runs`、`party_index`、`enable_650_abort`、`resume_checkpoint`） |
| `get_tower_status` | 查询实时状态、当前节点、最近日志与最新战报摘要 |
| `stop_tower_run` | 安全中止当前运行中的爬塔任务 |

---

## 源码安装、CLI 与自行打包

```powershell
# 安装运行环境（无需 PyTorch / Rust）
pip install -e ".[gui,mcp]"

# 启动桌面端 / MCP / CLI
stellasora-vita-gui
stellasora-vita-mcp
python -m stellasora_vita --single-run --preset "你的预设码" --party 1 --enable-650-abort

# 自行打包 Windows 便携版（自动排除 torch / Rust）
pip install -e ".[gui,mcp,build]"
python scripts/build_release.py --version 1.0.0
```

---

## 开源协议与致谢

- 本项目因桌面端集成 `PySide6-Fluent-Widgets`，采用 **GNU GPL-3.0** 协议开源（见 [LICENSE](LICENSE)）。
- 底层依赖 `MaaFramework`（LGPL-3.0 动态链接），爬塔流水线与机制致谢 `Yukikumo10/StellaSoraAutoTower`（MIT）、`MaaStellaSora`（MIT）、`StellaSora-Tower-Research`（MIT）及 Bilibili UP主 **阿维art**。完整出处与声明见 [CREDITS.md](CREDITS.md)。
