from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

try:
    import numpy as np
    import soundfile as sf
    import yaml
    from pedalboard import Pedalboard, PitchShift
    from scipy.signal import resample_poly
except ImportError as exc:  # pragma: no cover - exercised by preflight on broken environments
    raise SystemExit(
        "自动化音频依赖缺失。请使用 MSST-WebUI/env/python.exe，"
        "或在 automation/.venv 中安装 automation/requirements.txt。\n"
        f"原始错误：{exc}"
    ) from exc


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
MUSIC_ROOT = REPO_ROOT / "Music"
MODEL_REGISTRY = SCRIPT_DIR / "models.json"
TARGET_SAMPLE_RATE = 44_100
WINDOWS_INVALID = re.compile(r'[<>:"/\\|?*]')
SONG_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


@dataclass(frozen=True)
class Tools:
    demucs_python: Path
    pitch_python: Path
    ddsp_python: Path
    ddsp_main: Path
    ddsp_root: Path
    ffmpeg: Path
    ffprobe: Path


@dataclass(frozen=True)
class ModelSpec:
    id: str
    voice_id: str
    display_name: str
    engine: str
    version: str
    engine_id: str
    checkpoint: Path
    config: Path
    parameters: dict[str, Any]


@dataclass(frozen=True)
class SeparationRef:
    path: Path
    engine_id: str
    run_id: str | None

    @property
    def branch_name(self) -> str:
        if self.run_id:
            suffix = self.run_id.replace("run_", "r")
            return f"from_{self.engine_id}_{suffix}"
        return f"from_{self.engine_id}_legacy"


class RunLogger:
    def __init__(self, path: Path, dry_run: bool) -> None:
        self.path = path
        self.dry_run = dry_run

    def write(self, message: str) -> None:
        stamp = datetime.now().astimezone().isoformat(timespec="seconds")
        line = f"[{stamp}] {message}"
        print(line, flush=True)
        if not self.dry_run:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(line + "\n")


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def relative_to_repo(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


def ensure_inside(base: Path, candidate: Path) -> Path:
    resolved_base = base.resolve()
    resolved = candidate.resolve()
    if not resolved.is_relative_to(resolved_base):
        raise ValueError(f"路径超出允许范围：{resolved}")
    return resolved


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    os.replace(temporary, path)


def write_yaml(path: Path, data: dict[str, Any]) -> None:
    atomic_write_text(path, yaml.safe_dump(data, allow_unicode=True, sort_keys=False))


def write_json(path: Path, data: dict[str, Any]) -> None:
    atomic_write_text(path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256_file(path: Path, block_size: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(block_size):
            digest.update(block)
    return digest.hexdigest().upper()


def pitch_code(semitones: int) -> str:
    prefix = "p" if semitones >= 0 else "m"
    return f"key_{prefix}{abs(semitones):02d}"


def safe_title(title: str) -> str:
    cleaned = WINDOWS_INVALID.sub("_", title).strip().rstrip(".")
    if not cleaned:
        raise ValueError("歌曲标题清理后为空。")
    return cleaned


def quote_command(arguments: Iterable[object]) -> str:
    rendered: list[str] = []
    for argument in arguments:
        value = str(argument)
        if re.search(r"\s|[&()\[\]{}']", value):
            rendered.append('"' + value.replace('"', '\\"') + '"')
        else:
            rendered.append(value)
    return " ".join(rendered)


def invoke_command(
    arguments: list[object],
    logger: RunLogger,
    *,
    cwd: Path | None = None,
    dry_run: bool = False,
) -> None:
    command = [str(item) for item in arguments]
    logger.write(f"运行命令：{quote_command(command)}")
    if dry_run:
        return
    with subprocess.Popen(
        command,
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    ) as process:
        assert process.stdout is not None
        for line in process.stdout:
            logger.write(line.rstrip())
        return_code = process.wait()
    if return_code != 0:
        raise RuntimeError(f"外部命令失败，退出码 {return_code}：{command[0]}")


def get_tools() -> Tools:
    ddsp_root = REPO_ROOT / "DDSP" / "DDSP-SVC-6.2"
    return Tools(
        demucs_python=REPO_ROOT / "Demucs" / "env" / "python.exe",
        pitch_python=REPO_ROOT / "MSST-WebUI" / "env" / "python.exe",
        ddsp_python=ddsp_root / "env" / "python.exe",
        ddsp_main=ddsp_root / "main_reflow.py",
        ddsp_root=ddsp_root,
        ffmpeg=REPO_ROOT / "RVC" / "Applio" / "Applio-3.6.4" / "ffmpeg.exe",
        ffprobe=REPO_ROOT / "RVC" / "Applio" / "Applio-3.6.4" / "ffprobe.exe",
    )


def load_models() -> list[ModelSpec]:
    payload = read_json(MODEL_REGISTRY)
    models: list[ModelSpec] = []
    for item in payload.get("models", []):
        models.append(
            ModelSpec(
                id=item["id"],
                voice_id=item["voice_id"],
                display_name=item["display_name"],
                engine=item["engine"],
                version=str(item["version"]),
                engine_id=item["engine_id"],
                checkpoint=REPO_ROOT / item["checkpoint"],
                config=REPO_ROOT / item["config"],
                parameters=item["parameters"],
            )
        )
    return models


def preflight(tools: Tools, models: list[ModelSpec]) -> None:
    required = {
        "Demucs Python": tools.demucs_python,
        "Pitch Python": tools.pitch_python,
        "DDSP Python": tools.ddsp_python,
        "DDSP main": tools.ddsp_main,
        "FFmpeg": tools.ffmpeg,
        "FFprobe": tools.ffprobe,
        "Model registry": MODEL_REGISTRY,
    }
    failures = [f"{label}: {path}" for label, path in required.items() if not path.is_file()]
    for model in models:
        if not model.checkpoint.is_file():
            failures.append(f"模型权重：{model.checkpoint}")
        if not model.config.is_file():
            failures.append(f"模型配置：{model.config}")
    if failures:
        raise FileNotFoundError("预检失败，缺少以下文件：\n" + "\n".join(failures))
    if not MUSIC_ROOT.is_dir():
        raise FileNotFoundError(f"找不到 Music 目录：{MUSIC_ROOT}")


def select_item(prompt: str, items: list[Any], render) -> Any:
    if not items:
        raise ValueError(f"没有可选项：{prompt}")
    print(f"\n{prompt}")
    for index, item in enumerate(items, start=1):
        print(f"[{index}] {render(item)}")
    while True:
        raw = input("请输入编号：").strip()
        if raw.isdigit() and 1 <= int(raw) <= len(items):
            return items[int(raw) - 1]
        print("编号无效，请重试。")


def prompt_int(prompt: str, minimum: int, maximum: int) -> int:
    while True:
        raw = input(prompt).strip()
        try:
            value = int(raw)
        except ValueError:
            print("请输入整数。")
            continue
        if minimum <= value <= maximum:
            return value
        print(f"请输入 {minimum} 到 {maximum} 之间的整数。")


def prompt_yes_no(prompt: str, default: bool = True) -> bool:
    suffix = "[Y/n]" if default else "[y/N]"
    raw = input(f"{prompt} {suffix} ").strip().lower()
    if not raw:
        return default
    return raw in {"y", "yes", "是"}


def list_projects() -> list[Path]:
    return sorted(
        [path.parent for path in MUSIC_ROOT.glob("*/project.yaml")],
        key=lambda path: path.name.lower(),
    )


def resolve_project(value: str) -> Path:
    projects = list_projects()
    exact = [project for project in projects if project.name == value]
    if exact:
        return exact[0]
    by_id = [project for project in projects if project.name.split("__", 1)[0] == value]
    if len(by_id) == 1:
        return by_id[0]
    raise ValueError(f"找不到唯一歌曲工程：{value}")


def find_original(project: Path) -> Path:
    candidates = sorted((project / "00_source").glob("original_mix.*"))
    if not candidates:
        raise FileNotFoundError(f"工程没有 original_mix：{project}")
    return candidates[0]


def find_separations(project: Path) -> list[SeparationRef]:
    root = project / "10_separated"
    if not root.is_dir():
        return []
    results: list[SeparationRef] = []
    for engine_dir in sorted([path for path in root.iterdir() if path.is_dir()]):
        if (engine_dir / "vocals.wav").is_file() and (engine_dir / "instrumental.wav").is_file():
            results.append(SeparationRef(engine_dir, engine_dir.name, None))
        for run_dir in sorted(engine_dir.glob("run_*")):
            if (run_dir / "vocals.wav").is_file() and (run_dir / "instrumental.wav").is_file():
                results.append(SeparationRef(run_dir, engine_dir.name, run_dir.name))
    return results


def find_complete_shifted(project: Path, code: str) -> list[Path]:
    key_root = project / "20_variants" / code
    if not key_root.is_dir():
        return []
    candidates = [key_root] + sorted([path for path in key_root.iterdir() if path.is_dir()])
    return [
        path
        for path in candidates
        if (path / "01_shifted" / "vocals.wav").is_file()
        and (path / "01_shifted" / "instrumental.wav").is_file()
    ]


def resolve_relative_directory(project: Path, value: str) -> Path:
    candidate = Path(value)
    if not candidate.is_absolute():
        candidate = project / candidate
    resolved = ensure_inside(project, candidate)
    if not resolved.is_dir():
        raise FileNotFoundError(f"目录不存在：{resolved}")
    return resolved


def next_run_path(parent: Path) -> Path:
    numbers = []
    if parent.is_dir():
        for path in parent.glob("run_*" ):
            match = re.fullmatch(r"run_(\d+)", path.name)
            if match:
                numbers.append(int(match.group(1)))
    return parent / f"run_{max(numbers, default=0) + 1:03d}"


def latest_incomplete_run(parent: Path, expected: dict[str, Any]) -> Path | None:
    if not parent.is_dir():
        return None
    for run in sorted(parent.glob("run_*"), reverse=True):
        state_path = run / "pipeline_state.json"
        if not state_path.is_file():
            continue
        state = read_json(state_path)
        if state.get("status") == "completed":
            continue
        config = state.get("config", {})
        if all(config.get(key) == value for key, value in expected.items()):
            return run
    return None


def ffprobe_info(path: Path, tools: Tools) -> dict[str, Any]:
    command = [
        str(tools.ffprobe),
        "-v",
        "error",
        "-select_streams",
        "a:0",
        "-show_entries",
        "stream=codec_name,sample_rate,channels,bits_per_sample:format=duration",
        "-of",
        "json",
        str(path),
    ]
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode != 0:
        raise RuntimeError(f"FFprobe 无法读取 {path}：{result.stderr.strip()}")
    payload = json.loads(result.stdout)
    if not payload.get("streams"):
        raise RuntimeError(f"文件没有音频流：{path}")
    stream = payload["streams"][0]
    return {
        "codec_name": stream.get("codec_name"),
        "sample_rate": int(stream.get("sample_rate", 0)),
        "channels": int(stream.get("channels", 0)),
        "bits_per_sample": int(stream.get("bits_per_sample", 0)),
        "duration": float(payload.get("format", {}).get("duration", 0.0)),
    }


def validate_audio(path: Path, tools: Tools, logger: RunLogger, expected_rate: int | None = None) -> dict[str, Any]:
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(f"音频输出不存在或为空：{path}")
    info = ffprobe_info(path, tools)
    if info["duration"] <= 0:
        raise RuntimeError(f"音频时长无效：{path}")
    if expected_rate and info["sample_rate"] != expected_rate:
        raise RuntimeError(f"采样率不符合预期：{path}，得到 {info['sample_rate']} Hz")
    logger.write(
        f"音频验证通过：{relative_to_repo(path)} | {info['sample_rate']} Hz | "
        f"{info['channels']} ch | {info['duration']:.3f} s"
    )
    return info


def pitch_shift_audio(source: Path, destination: Path, semitones: int, logger: RunLogger) -> None:
    logger.write(f"变调：{source} -> {destination}，半音={semitones}")
    audio, sample_rate = sf.read(source, dtype="float32", always_2d=True)
    if sample_rate != TARGET_SAMPLE_RATE:
        divisor = math.gcd(sample_rate, TARGET_SAMPLE_RATE)
        audio = resample_poly(
            audio,
            TARGET_SAMPLE_RATE // divisor,
            sample_rate // divisor,
            axis=0,
            window=("kaiser", 8.6),
        ).astype(np.float32, copy=False)
    expected_frames = audio.shape[0]
    if semitones:
        board = Pedalboard([PitchShift(semitones=float(semitones))])
        shifted = board(audio.T, TARGET_SAMPLE_RATE, reset=True).T
    else:
        shifted = audio
    if shifted.shape[0] > expected_frames:
        shifted = shifted[:expected_frames]
    elif shifted.shape[0] < expected_frames:
        padding = np.zeros((expected_frames - shifted.shape[0], shifted.shape[1]), dtype=np.float32)
        shifted = np.concatenate([shifted, padding], axis=0)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.stem + ".partial.wav")
    sf.write(temporary, shifted, TARGET_SAMPLE_RATE, subtype="PCM_24")
    os.replace(temporary, destination)


def copy_atomic(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".partial")
    shutil.copy2(source, temporary)
    os.replace(temporary, destination)


def create_demucs_separation(
    source: Path,
    destination: SeparationRef,
    separator_model: str,
    tools: Tools,
    logger: RunLogger,
    dry_run: bool,
) -> None:
    vocals_out = destination.path / "vocals.wav"
    instrumental_out = destination.path / "instrumental.wav"
    if vocals_out.is_file() and instrumental_out.is_file():
        logger.write(f"复用已完成分离：{relative_to_repo(destination.path)}")
        return
    temporary_root = destination.path / "_demucs_output"
    command = [
        tools.demucs_python,
        "-m",
        "demucs",
        "-n",
        separator_model,
        "--two-stems",
        "vocals",
        "-o",
        temporary_root,
        source,
    ]
    invoke_command(command, logger, dry_run=dry_run)
    if dry_run:
        return
    vocals_candidates = list(temporary_root.rglob("vocals.wav"))
    instrumental_candidates = list(temporary_root.rglob("no_vocals.wav"))
    if len(vocals_candidates) != 1 or len(instrumental_candidates) != 1:
        raise RuntimeError("Demucs 输出数量异常，无法唯一定位 vocals.wav/no_vocals.wav。")
    copy_atomic(vocals_candidates[0], vocals_out)
    copy_atomic(instrumental_candidates[0], instrumental_out)
    if temporary_root.resolve().parent != destination.path.resolve():
        raise RuntimeError("拒绝清理未验证的 Demucs 临时目录。")
    shutil.rmtree(temporary_root)
    write_yaml(
        destination.path / "separation.yaml",
        {
            "schema_version": 2,
            "engine": "demucs",
            "model": separator_model,
            "mode": "two_stems_vocals",
            "created_at": now_iso(),
            "source": relative_to_repo(source),
            "outputs": {"vocals": "vocals.wav", "instrumental": "instrumental.wav"},
            "command": [str(item) for item in command],
        },
    )


def ensure_shifted_variant(
    separation: SeparationRef,
    variant: Path,
    semitones: int,
    tools: Tools,
    logger: RunLogger,
    dry_run: bool,
) -> tuple[Path, Path]:
    vocals_out = variant / "01_shifted" / "vocals.wav"
    instrumental_out = variant / "01_shifted" / "instrumental.wav"
    if vocals_out.is_file() and instrumental_out.is_file():
        logger.write(f"复用已完成变调：{relative_to_repo(variant)}")
        return vocals_out, instrumental_out
    logger.write(f"计划同步变调人声和伴奏：{semitones:+d} 半音")
    if dry_run:
        return vocals_out, instrumental_out
    pitch_shift_audio(separation.path / "vocals.wav", vocals_out, semitones, logger)
    pitch_shift_audio(separation.path / "instrumental.wav", instrumental_out, semitones, logger)
    vocals_info = validate_audio(vocals_out, tools, logger, TARGET_SAMPLE_RATE)
    instrumental_info = validate_audio(instrumental_out, tools, logger, TARGET_SAMPLE_RATE)
    if abs(vocals_info["duration"] - instrumental_info["duration"]) > 0.05:
        raise RuntimeError("变调后人声与伴奏长度差超过 50 ms，拒绝继续自动混音。")
    write_yaml(
        variant / "recipe.yaml",
        {
            "schema_version": 2,
            "pitch_code": pitch_code(semitones),
            "pitch_semitones": semitones,
            "pitch_tool": "pedalboard.PitchShift (Rubber Band)",
            "tempo_changed": False,
            "separation_ref": relative_to_repo(separation.path),
            "created_at": now_iso(),
            "tracks": {
                "vocals": {"path": "01_shifted/vocals.wav", "sha256": sha256_file(vocals_out)},
                "instrumental": {
                    "path": "01_shifted/instrumental.wav",
                    "sha256": sha256_file(instrumental_out),
                },
            },
            "audio": {"sample_rate": TARGET_SAMPLE_RATE, "subtype": "PCM_24"},
        },
    )
    return vocals_out, instrumental_out


def convert_ddsp(
    source_vocal: Path,
    output_vocal: Path,
    model: ModelSpec,
    tools: Tools,
    logger: RunLogger,
    dry_run: bool,
) -> None:
    if output_vocal.is_file():
        logger.write(f"复用已完成 DDSP 人声：{relative_to_repo(output_vocal)}")
        return
    output_vocal.parent.mkdir(parents=True, exist_ok=True) if not dry_run else None
    temporary = output_vocal.with_name(output_vocal.stem + ".partial.wav")
    parameters = model.parameters
    command = [
        tools.ddsp_python,
        tools.ddsp_main,
        "-i",
        source_vocal,
        "-m",
        model.checkpoint,
        "-o",
        temporary,
        "-k",
        parameters["key"],
        "-id",
        parameters["speaker_id"],
        "-step",
        parameters["infer_step"],
        "-method",
        parameters["method"],
        "-ts",
        parameters["t_start"],
    ]
    invoke_command(command, logger, cwd=tools.ddsp_root, dry_run=dry_run)
    if dry_run:
        return
    validate_audio(temporary, tools, logger, TARGET_SAMPLE_RATE)
    os.replace(temporary, output_vocal)


def auto_mix(
    instrumental: Path,
    converted_vocal: Path,
    mix_output: Path,
    preview_output: Path,
    delivery_output: Path,
    instrumental_gain_db: float,
    vocal_gain_db: float,
    tools: Tools,
    logger: RunLogger,
    dry_run: bool,
) -> None:
    mix_output.parent.mkdir(parents=True, exist_ok=True) if not dry_run else None
    mix_temporary = mix_output.with_name(mix_output.stem + ".partial.wav")
    filter_graph = (
        f"[0:a]volume={instrumental_gain_db:.2f}dB,aformat=channel_layouts=stereo[i];"
        f"[1:a]volume={vocal_gain_db:.2f}dB,pan=stereo|c0=c0|c1=c0,apad[v];"
        "[i][v]amerge=inputs=2[m];"
        "[m]pan=stereo|c0=c0+c2|c1=c1+c3,alimiter=limit=0.891251:level=false[out]"
    )
    mix_command = [
        tools.ffmpeg,
        "-hide_banner",
        "-y",
        "-i",
        instrumental,
        "-i",
        converted_vocal,
        "-filter_complex",
        filter_graph,
        "-map",
        "[out]",
        "-ar",
        TARGET_SAMPLE_RATE,
        "-ac",
        2,
        "-c:a",
        "pcm_s24le",
        mix_temporary,
    ]
    if not mix_output.is_file():
        invoke_command(mix_command, logger, dry_run=dry_run)
        if not dry_run:
            validate_audio(mix_temporary, tools, logger, TARGET_SAMPLE_RATE)
            os.replace(mix_temporary, mix_output)
    else:
        logger.write(f"复用自动混音：{relative_to_repo(mix_output)}")
    preview_command = [
        tools.ffmpeg,
        "-hide_banner",
        "-y",
        "-i",
        mix_output,
        "-c:a",
        "libmp3lame",
        "-b:a",
        "320k",
        preview_output,
    ]
    if not preview_output.is_file():
        invoke_command(preview_command, logger, dry_run=dry_run)
    delivery_command = [
        tools.ffmpeg,
        "-hide_banner",
        "-y",
        "-i",
        mix_output,
        "-c:a",
        "flac",
        "-sample_fmt",
        "s32",
        delivery_output,
    ]
    if not delivery_output.is_file():
        delivery_output.parent.mkdir(parents=True, exist_ok=True) if not dry_run else None
        invoke_command(delivery_command, logger, dry_run=dry_run)
    if not dry_run:
        validate_audio(preview_output, tools, logger)
        validate_audio(delivery_output, tools, logger, TARGET_SAMPLE_RATE)
        write_yaml(
            mix_output.parent / "mix.yaml",
            {
                "schema_version": 2,
                "created_at": now_iso(),
                "kind": "automatic_draft",
                "instrumental": relative_to_repo(instrumental),
                "converted_vocal": relative_to_repo(converted_vocal),
                "instrumental_gain_db": instrumental_gain_db,
                "vocal_gain_db": vocal_gain_db,
                "limiter_dbfs": -1.0,
                "outputs": {
                    "wav": mix_output.name,
                    "preview_mp3": preview_output.name,
                    "delivery_flac": relative_to_repo(delivery_output),
                },
            },
        )


def choose_existing_source(
    project: Path,
    code: str,
    args: argparse.Namespace,
    interactive: bool,
) -> tuple[str, Path | SeparationRef | None]:
    shifted = find_complete_shifted(project, code)
    separations = find_separations(project)
    if args.variant_ref:
        variant = resolve_relative_directory(project, args.variant_ref)
        required = [variant / "01_shifted" / "vocals.wav", variant / "01_shifted" / "instrumental.wav"]
        if not all(path.is_file() for path in required):
            raise ValueError("--variant-ref 没有完整的人声和伴奏。")
        return "shifted", variant
    if args.separation_ref:
        path = resolve_relative_directory(project, args.separation_ref)
        if not (path / "vocals.wav").is_file() or not (path / "instrumental.wav").is_file():
            raise ValueError("--separation-ref 没有完整的人声和伴奏。")
        relative = path.relative_to(project / "10_separated")
        engine_id = relative.parts[0]
        run_id = relative.parts[1] if len(relative.parts) > 1 else None
        return "reuse", SeparationRef(path, engine_id, run_id)
    mode = args.separation_mode
    if not interactive:
        if mode == "shifted":
            if not shifted:
                raise ValueError("没有可复用的完整变调版本。")
            return "shifted", shifted[-1]
        if mode == "reuse":
            if not separations:
                raise ValueError("没有可复用的完整分离结果。")
            return "reuse", separations[-1]
        if mode == "new":
            return "new", None
        if shifted:
            return "shifted", shifted[-1]
        if separations:
            return "reuse", separations[-1]
        return "new", None
    choices: list[tuple[str, Any, str]] = []
    for variant in shifted:
        choices.append(("shifted", variant, f"复用完整变调版本：{relative_to_repo(variant)}"))
    for separation in separations:
        choices.append(("reuse", separation, f"复用分离结果并生成变调：{relative_to_repo(separation.path)}"))
    choices.append(("new", None, "重新运行 Demucs 分离并建立新配置"))
    selected = select_item("请选择已有工程的处理起点", choices, lambda item: item[2])
    return selected[0], selected[1]


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="VoiceChanging 全流程自动化")
    parser.add_argument("--mode", choices=["new", "existing"], help="新建或复用歌曲工程；省略时进入交互模式")
    parser.add_argument("--input-song", type=Path, help="新建工程的原始歌曲")
    parser.add_argument("--title", help="歌曲标题")
    parser.add_argument("--song-id", help="小写 ASCII 歌曲 ID")
    parser.add_argument("--project", help="已有工程目录名或 song_id")
    parser.add_argument("--pitch", type=int, help="升降半音，范围 -24..24")
    parser.add_argument("--model-id", help="models.json 中的模型 ID")
    parser.add_argument("--separator-model", choices=["htdemucs_ft", "htdemucs"], default="htdemucs_ft")
    parser.add_argument("--separation-mode", choices=["auto", "new", "reuse", "shifted"], default="auto")
    parser.add_argument("--separation-ref", help="相对歌曲工程的已有分离目录")
    parser.add_argument("--variant-ref", help="相对歌曲工程的完整变调目录")
    parser.add_argument("--instrumental-gain-db", type=float, default=-2.0)
    parser.add_argument("--vocal-gain-db", type=float, default=0.0)
    parser.add_argument("--resume", action="store_true", help="继续相同配置最近的未完成运行")
    parser.add_argument("--dry-run", action="store_true", help="只显示计划，不写文件或运行模型")
    parser.add_argument("--list-models", action="store_true")
    parser.add_argument("--list-projects", action="store_true")
    return parser


def resolve_interactive_args(args: argparse.Namespace, models: list[ModelSpec]) -> tuple[bool, ModelSpec]:
    interactive = args.mode is None
    if interactive:
        args.mode = select_item(
            "请选择操作",
            [("new", "新建歌曲工程"), ("existing", "在已有歌曲工程中增加配置")],
            lambda item: item[1],
        )[0]
    if args.mode == "new":
        if interactive:
            args.input_song = Path(input("请输入原始歌曲路径：").strip().strip('"'))
            args.title = input("请输入歌曲标题：").strip()
            args.song_id = input("请输入小写 ASCII song_id（例如 fukua）：").strip().lower()
        if not args.input_song or not args.title or not args.song_id:
            raise ValueError("新建工程必须提供 --input-song、--title 和 --song-id。")
    else:
        if interactive:
            project = select_item("请选择歌曲工程", list_projects(), lambda path: path.name)
            args.project = project.name
        if not args.project:
            raise ValueError("已有工程模式必须提供 --project。")
    if interactive:
        args.pitch = prompt_int("请输入变调半音（-24..24）：", -24, 24)
    if args.pitch is None or not -24 <= args.pitch <= 24:
        raise ValueError("必须提供 -24 到 24 之间的 --pitch。")
    available_models = [model for model in models if model.checkpoint.is_file() and model.config.is_file()]
    if interactive:
        model = select_item(
            "请选择声线模型",
            available_models,
            lambda item: f"{item.display_name} | {item.id}",
        )
        args.model_id = model.id
    matches = [model for model in available_models if model.id == args.model_id]
    if len(matches) != 1:
        raise ValueError(f"找不到可用模型：{args.model_id}")
    return interactive, matches[0]


def run_pipeline(args: argparse.Namespace, tools: Tools, models: list[ModelSpec]) -> Path:
    interactive, model = resolve_interactive_args(args, models)
    code = pitch_code(args.pitch)
    new_project = args.mode == "new"
    if new_project:
        input_song = args.input_song.expanduser().resolve()
        if not input_song.is_file():
            raise FileNotFoundError(f"原始歌曲不存在：{input_song}")
        if not SONG_ID_PATTERN.fullmatch(args.song_id):
            raise ValueError("song_id 只能包含小写字母、数字、连字符和下划线，且必须以字母或数字开头。")
        title = safe_title(args.title)
        project = MUSIC_ROOT / f"{args.song_id}__{title}"
        if project.exists():
            raise FileExistsError(f"歌曲工程已存在，请改用 existing 模式：{project}")
        original = project / "00_source" / f"original_mix{input_song.suffix.lower()}"
        source_for_separation = original
        selected_mode = "new"
        selected_source: Path | SeparationRef | None = None
    else:
        project = resolve_project(args.project)
        input_song = None
        original = find_original(project)
        source_for_separation = original
        selected_mode, selected_source = choose_existing_source(project, code, args, interactive)
        args.song_id = project.name.split("__", 1)[0]
        title = project.name.split("__", 1)[1] if "__" in project.name else project.name

    if selected_mode == "new":
        engine_id = f"demucs_{args.separator_model}"
        separation_parent = project / "10_separated" / engine_id
        separation_run = next_run_path(separation_parent)
        separation = SeparationRef(separation_run, engine_id, separation_run.name)
        variant = project / "20_variants" / code / separation.branch_name
    elif selected_mode == "reuse":
        assert isinstance(selected_source, SeparationRef)
        separation = selected_source
        variant = project / "20_variants" / code / separation.branch_name
    else:
        assert isinstance(selected_source, Path)
        variant = selected_source
        separation = SeparationRef(Path(), "reused_shifted", None)

    model_parent = variant / "02_voices" / model.voice_id / model.engine_id
    expected_config = {
        "project": project.name,
        "pitch": args.pitch,
        "model_id": model.id,
        "variant": relative_to_repo(variant),
    }
    incomplete = latest_incomplete_run(model_parent, expected_config)
    use_resume = False
    if incomplete and (args.resume or (interactive and prompt_yes_no(f"发现未完成运行 {incomplete.name}，是否继续？"))):
        run_dir = incomplete
        use_resume = True
    else:
        run_dir = next_run_path(model_parent)
    state_path = run_dir / "pipeline_state.json"
    log_path = run_dir / "run.log"
    logger = RunLogger(log_path, args.dry_run)

    if use_resume:
        state = read_json(state_path)
        state["status"] = "running"
        state["resumed_at"] = now_iso()
    else:
        state = {
            "schema_version": 1,
            "status": "planned" if args.dry_run else "running",
            "created_at": now_iso(),
            "config": expected_config,
            "stages": {
                "source": "pending",
                "separation": "pending",
                "pitch_shift": "pending",
                "conversion": "pending",
                "mix": "pending",
                "delivery": "pending",
            },
        }
    if not args.dry_run:
        write_json(state_path, state)

    logger.write(f"工程：{project}")
    logger.write(f"调性：{args.pitch:+d} 半音 ({code})")
    logger.write(f"模型：{model.display_name} ({model.id})")
    logger.write(f"运行目录：{run_dir}")
    logger.write(f"模式：{'DRY RUN' if args.dry_run else 'EXECUTE'}")

    if args.dry_run:
        if new_project:
            logger.write(f"将复制原曲：{input_song} -> {original}")
        if selected_mode == "new":
            logger.write(f"将新建分离：{separation.path}")
        elif selected_mode == "reuse":
            logger.write(f"将复用分离：{separation.path}")
        else:
            logger.write(f"将复用变调：{variant}")

    try:
        if new_project:
            if not args.dry_run:
                copy_atomic(input_song, original)
                write_yaml(
                    project / "project.yaml",
                    {
                        "schema_version": 2,
                        "song_id": args.song_id,
                        "title": title,
                        "created_at": now_iso(),
                        "source": {
                            "path": relative_to_repo(original),
                            "sha256": sha256_file(original),
                            "imported_from": str(input_song),
                        },
                    },
                )
            state["stages"]["source"] = "completed"
        else:
            state["stages"]["source"] = "reused"
        if not args.dry_run:
            write_json(state_path, state)

        if selected_mode == "new":
            create_demucs_separation(
                source_for_separation,
                separation,
                args.separator_model,
                tools,
                logger,
                args.dry_run,
            )
            if not args.dry_run:
                validate_audio(separation.path / "vocals.wav", tools, logger, TARGET_SAMPLE_RATE)
                validate_audio(separation.path / "instrumental.wav", tools, logger, TARGET_SAMPLE_RATE)
            state["stages"]["separation"] = "completed"
        elif selected_mode == "reuse":
            state["stages"]["separation"] = "reused"
        else:
            state["stages"]["separation"] = "covered_by_shifted_variant"
        if not args.dry_run:
            write_json(state_path, state)

        if selected_mode == "shifted":
            shifted_vocal = variant / "01_shifted" / "vocals.wav"
            shifted_instrumental = variant / "01_shifted" / "instrumental.wav"
            state["stages"]["pitch_shift"] = "reused"
        else:
            shifted_vocal, shifted_instrumental = ensure_shifted_variant(
                separation,
                variant,
                args.pitch,
                tools,
                logger,
                args.dry_run,
            )
            state["stages"]["pitch_shift"] = "completed"
        if not args.dry_run:
            write_json(state_path, state)

        converted_vocal = run_dir / "01_converted" / "vocals.wav"
        if not args.dry_run:
            write_yaml(
                run_dir / "inference.yaml",
                {
                    "schema_version": 2,
                    "created_at": now_iso(),
                    "voice_id": model.voice_id,
                    "display_name": model.display_name,
                    "model_id": model.id,
                    "engine": model.engine,
                    "version": model.version,
                    "checkpoint": relative_to_repo(model.checkpoint),
                    "source_vocal": relative_to_repo(shifted_vocal),
                    "parameters": model.parameters,
                    "output": "01_converted/vocals.wav",
                },
            )
        convert_ddsp(shifted_vocal, converted_vocal, model, tools, logger, args.dry_run)
        if not args.dry_run:
            converted_info = validate_audio(converted_vocal, tools, logger, TARGET_SAMPLE_RATE)
            source_info = validate_audio(shifted_vocal, tools, logger, TARGET_SAMPLE_RATE)
            if abs(converted_info["duration"] - source_info["duration"]) > 0.5:
                logger.write("警告：DDSP 输出与输入长度差超过 500 ms，请试听检查对齐。")
        state["stages"]["conversion"] = "completed"
        if not args.dry_run:
            write_json(state_path, state)

        mix_dir = run_dir / "02_mix"
        delivery_dir = run_dir / "03_delivery"
        mix_output = mix_dir / "mix_auto_v01.wav"
        preview_output = mix_dir / "mix_preview.mp3"
        delivery_output = delivery_dir / (
            f"{args.song_id}__{code}__{model.voice_id}__{model.id}__auto_mix.flac"
        )
        auto_mix(
            shifted_instrumental,
            converted_vocal,
            mix_output,
            preview_output,
            delivery_output,
            args.instrumental_gain_db,
            args.vocal_gain_db,
            tools,
            logger,
            args.dry_run,
        )
        state["stages"]["mix"] = "completed"
        state["stages"]["delivery"] = "completed"
        state["status"] = "completed"
        state["completed_at"] = now_iso()
        if not args.dry_run:
            state["outputs"] = {
                "converted_vocal": relative_to_repo(converted_vocal),
                "mix_wav": relative_to_repo(mix_output),
                "preview_mp3": relative_to_repo(preview_output),
                "delivery_flac": relative_to_repo(delivery_output),
            }
            write_json(state_path, state)
        if args.dry_run:
            logger.write("DRY RUN 计划检查完成；未写文件、未运行模型。")
        else:
            logger.write("全流程完成。自动混音为草稿，请试听确认。")
        logger.write(f"结果目录：{run_dir}")
        return run_dir
    except Exception as exc:
        state["status"] = "failed"
        state["failed_at"] = now_iso()
        state["error"] = str(exc)
        if not args.dry_run:
            write_json(state_path, state)
        logger.write(f"流程失败：{exc}")
        raise


def main(argv: list[str] | None = None) -> int:
    parser = make_parser()
    args = parser.parse_args(argv)
    tools = get_tools()
    models = load_models()
    if args.list_models:
        for model in models:
            status = "ready" if model.checkpoint.is_file() and model.config.is_file() else "missing"
            print(f"{model.id}\t{model.display_name}\t{status}")
        return 0
    if args.list_projects:
        for project in list_projects():
            print(project.name)
        return 0
    preflight(tools, models)
    run_pipeline(args, tools, models)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\n用户取消。", file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        print(f"错误：{exc}", file=sys.stderr)
        raise SystemExit(1)
