# Voice Pipeline Automation

本目录是 `Music/` 的标准入口。脚本按固定顺序处理：导入原曲 → Demucs 分离 → 人声和伴奏同步变调 → DDSP 换声 → 自动混音 → WAV/MP3/FLAC 交付。

## 启动与依赖

从仓库根目录运行交互向导：

```powershell
.\automation\Invoke-VoicePipeline.ps1
```

引导脚本优先使用 `automation/.venv`，否则复用 `MSST-WebUI/env`。当前 MSST 环境已包含 Pedalboard/Rubber Band、SoundFile、SciPy 和 PyYAML，不需额外安装变调工具。若新建独立环境，安装 `automation/requirements.txt`。Demucs 和 DDSP 始终由它们各自的 `env/python.exe` 运行。

## 命令示例

从带原唱和伴奏的音频新建歌曲树：

```powershell
.\automation\Invoke-VoicePipeline.ps1 `
  --mode new --input-song 'D:\Audio\song.flac' `
  --title '歌曲名' --song-id song-id --pitch 8 `
  --model-id ddsp62_mutsumi_s20000
```

在已有歌曲中新增另一配置：

```powershell
.\automation\Invoke-VoicePipeline.ps1 `
  --mode existing --project song-id --pitch 5 `
  --model-id ddsp62_anon_s12000 --separation-mode auto
```

`--separation-mode auto` 优先复用可用的已分离/已变调轨道；`new` 强制新建 Demucs run；`reuse` 与 `shifted` 可分别配合 `--separation-ref` 或 `--variant-ref` 指定来源。默认分离模型为 `htdemucs_ft`。

## 对 Agent 的执行规则

- 先运行 `--list-projects` 和 `--list-models`，确认工程与模型 ID。
- 首次执行建议加 `--dry-run`；它不创建文件、不调用模型。
- 中断后使用原参数加 `--resume`，脚本会继续配置相同的最近未完成 `run_NNN`。
- 不要覆盖 `00_source`。新分离、模型输出和混音都必须创建新 run。
- DDSP 固定使用 6.2；输入轨已由 Pedalboard 变调，因此 DDSP 的 `key` 保持 `0`。
- `mix_auto_v01.wav` 只是限幅的可试听草稿，不得对外声称为完成母带。

模型注册表在 `models.json`；当前可选 `ddsp62_mutsumi_s20000`、`ddsp62_anon_s12000`、`ddsp62_taki_s20000`、`ddsp62_soyo_s14000` 和 `ddsp62_tomori_s30000`。每个运行保存 `inference.yaml`、`pipeline_state.json` 和 `run.log`。输出位于：

```text
Music/<song>/20_variants/key_<pitch>/from_<separation>/
├── 01_shifted/{vocals.wav,instrumental.wav}
└── 02_voices/<voice>/<engine>/run_NNN/
    ├── 01_converted/vocals.wav
    ├── 02_mix/{mix_auto_v01.wav,mix_preview.mp3}
    └── 03_delivery/<descriptive-name>.flac
```

## 验证

```powershell
$env:PYTHONIOENCODING = 'utf-8'
& '.\MSST-WebUI\env\python.exe' -m unittest discover -s '.\automation\tests' -v
```

测试覆盖命名、变调保长及 FFmpeg 三种输出。模型端到端测试需另用短音频执行完整命令。
