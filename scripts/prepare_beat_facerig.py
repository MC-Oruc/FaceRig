"""Download a capped BEAT facial JSON subset and convert it to FaceRig NPZ."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import argparse
import json
from pathlib import Path
import re
import sys
import urllib.parse
import urllib.request

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from facerig.models.blendshapes import BLENDSHAPE_NAMES, EMOTION_NAMES
from facerig.synthetic.constraints import apply_constraints


HF_DATASET = "H-Liu1997/BEAT"
BEAT_ROOT = "beat_english_v0.2.1/beat_english_v0.2.1"
RESOLVE_BASE = f"https://huggingface.co/datasets/{HF_DATASET}/resolve/main"
API_BASE = f"https://huggingface.co/api/datasets/{HF_DATASET}/tree/main"
TARGET_FRAMES_DEFAULT = 200_000
MAX_TARGET_FRAMES = 220_000
DEFAULT_MAX_DOWNLOADED_JSON = 300


@dataclass(frozen=True)
class BeatJsonClip:
    speaker: int
    stem: str
    json_path: str
    json_size: int


@dataclass(frozen=True)
class PrepareConfig:
    target_frames: int = TARGET_FRAMES_DEFAULT
    output_path: Path = ROOT / "data" / "processed" / "beat_facerig_200k.npz"
    metadata_path: Path = ROOT / "data" / "processed" / "beat_facerig_200k_metadata.json"
    raw_dir: Path = ROOT / "data" / "raw" / "beat_facerig_200k"
    start_speaker: int = 1
    end_speaker: int = 30
    fps: int = 30
    force: bool = False
    max_downloaded_json: int = DEFAULT_MAX_DOWNLOADED_JSON


def main() -> None:
    args = _parse_args()
    config = PrepareConfig(
        target_frames=int(args.target_frames),
        output_path=Path(args.output),
        metadata_path=Path(args.metadata),
        raw_dir=Path(args.raw_dir),
        start_speaker=int(args.start_speaker),
        end_speaker=int(args.end_speaker),
        fps=int(args.fps),
        force=bool(args.force),
        max_downloaded_json=int(args.max_downloaded_json),
    )
    prepare_dataset(config)


def prepare_dataset(config: PrepareConfig) -> None:
    """Download only facial JSON files until the target frame count is reached."""

    _validate_prepare_config(config)
    _check_output_paths(config)
    config.raw_dir.mkdir(parents=True, exist_ok=True)
    config.output_path.parent.mkdir(parents=True, exist_ok=True)
    config.metadata_path.parent.mkdir(parents=True, exist_ok=True)

    chunks = _empty_chunks()
    clip_summaries: list[dict] = []
    downloaded_json_count = 0
    downloaded_raw_bytes = 0
    sequence_id = 0

    for speaker in range(config.start_speaker, config.end_speaker + 1):
        for clip in list_speaker_json_clips(speaker):
            if _chunk_frame_count(chunks) >= config.target_frames:
                break
            if downloaded_json_count >= config.max_downloaded_json:
                raise RuntimeError(
                    "Refusing to download more JSON files before target was reached: "
                    f"{config.max_downloaded_json}"
                )

            local_path = _download_json_clip(clip, config.raw_dir)
            downloaded_json_count += 1
            downloaded_raw_bytes += clip.json_size
            remaining = config.target_frames - _chunk_frame_count(chunks)
            try:
                used_frames = _append_clip(chunks, clip_summaries, clip, local_path, sequence_id, remaining, config)
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                print(f"skipped non-facial or invalid JSON: {clip.json_path} ({exc})")
                continue
            if used_frames <= 0:
                continue
            sequence_id += 1
            print(
                f"{downloaded_json_count:03d} json "
                f"frames={_chunk_frame_count(chunks)}/{config.target_frames} {clip.stem}"
            )

        if _chunk_frame_count(chunks) >= config.target_frames:
            break

    if _chunk_frame_count(chunks) < config.target_frames:
        raise RuntimeError(
            f"Only prepared {_chunk_frame_count(chunks)} frames before source listing ended"
        )

    dataset = _dataset_from_chunks(chunks)
    save_dataset(dataset, clip_summaries, config, downloaded_json_count, downloaded_raw_bytes)


def convert_json_clips(
    downloaded: list[tuple[BeatJsonClip, Path]],
    config: PrepareConfig,
) -> tuple[dict[str, np.ndarray], list[dict]]:
    """Convert already available BEAT JSON clips without network access."""

    _validate_prepare_config(config)
    chunks = _empty_chunks()
    clip_summaries: list[dict] = []
    for sequence_id, (clip, json_path) in enumerate(downloaded):
        remaining = config.target_frames - _chunk_frame_count(chunks)
        if remaining <= 0:
            break
        _append_clip(chunks, clip_summaries, clip, json_path, sequence_id, remaining, config)
    if _chunk_frame_count(chunks) == 0:
        raise ValueError("No usable BEAT facial frames were converted")
    return _dataset_from_chunks(chunks), clip_summaries


def list_speaker_json_clips(speaker: int) -> list[BeatJsonClip]:
    """List only JSON files for one BEAT speaker directory."""

    prefix = f"{BEAT_ROOT}/{speaker}"
    clips: list[BeatJsonClip] = []
    for item in list_tree(prefix):
        path = str(item.get("path", ""))
        if Path(path).suffix.lower() != ".json":
            continue
        size = int(item.get("size") or 0)
        if size <= 0:
            continue
        stem = str(Path(path).with_suffix("")).replace("\\", "/")
        clips.append(BeatJsonClip(speaker=speaker, stem=stem, json_path=path, json_size=size))
    return sorted(clips, key=lambda clip: clip.json_path)


def list_tree(prefix: str) -> list[dict]:
    escaped = "/".join(urllib.parse.quote(part) for part in prefix.split("/"))
    url = f"{API_BASE}/{escaped}?recursive=true&expand=true&limit=50"
    items: list[dict] = []
    while url:
        with urllib.request.urlopen(url, timeout=60) as response:
            items.extend(json.load(response))
            link = response.headers.get("Link") or ""
        match = re.search(r'<([^>]+)>; rel="next"', link)
        url = match.group(1) if match else ""
    return items


def save_dataset(
    dataset: dict[str, np.ndarray],
    clips: list[dict],
    config: PrepareConfig,
    downloaded_json_count: int = 0,
    downloaded_raw_bytes: int = 0,
) -> None:
    """Save FaceRig-ready NPZ plus JSON metadata."""

    config.output_path.parent.mkdir(parents=True, exist_ok=True)
    config.metadata_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(config.output_path, **dataset)
    metadata = {
        "source": "BEAT",
        "source_dataset": HF_DATASET,
        "target": "FaceRig",
        "created_by": "scripts/prepare_beat_facerig.py",
        "config": _json_config(config),
        "clip_count": len(clips),
        "speakers": sorted({int(item["speaker"]) for item in clips}),
        "total_frames": int(dataset["y"].shape[0]),
        "fps": config.fps,
        "duration_seconds_from_frames": int(dataset["y"].shape[0]) / float(config.fps),
        "downloaded_json_count": int(downloaded_json_count),
        "downloaded_raw_bytes": int(downloaded_raw_bytes),
        "arrays": {key: list(value.shape) for key, value in dataset.items() if hasattr(value, "shape")},
        "emotion_names": EMOTION_NAMES,
        "blendshape_names": BLENDSHAPE_NAMES,
        "clips": clips,
        "notes": [
            "Only facial JSON files were downloaded.",
            "WAV/audio files were not downloaded.",
            "BVH/body motion files were not downloaded.",
            "BEAT has no FaceRig emotion labels; emotion_values are pseudo-labels inferred from facial blendshapes.",
            "Missing source blendshapes are zero-filled.",
            "mouthUpperUp is derived from mouthUpperUpLeft and mouthUpperUpRight when needed.",
        ],
    }
    config.metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"saved {config.output_path}")
    print(f"saved {config.metadata_path}")


def load_facerig_sequence(json_path: Path) -> tuple[np.ndarray, list[str], int]:
    """Load one BEAT facial JSON and map it to FaceRig blendshape order."""

    with json_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    source_names = [str(name) for name in data["names"]]
    frames = data["frames"]
    if not isinstance(frames, list) or not frames:
        raise ValueError("frames must be a non-empty list")
    source_weights = np.asarray([frame["weights"] for frame in frames], dtype=np.float32)
    if source_weights.ndim != 2:
        raise ValueError("weights must be a 2D array")
    if source_weights.shape[1] < len(source_names):
        raise ValueError("weights width is smaller than names count")

    name_to_index = {name: index for index, name in enumerate(source_names)}
    result = np.zeros((source_weights.shape[0], len(BLENDSHAPE_NAMES)), dtype=np.float32)
    for target_index, name in enumerate(BLENDSHAPE_NAMES):
        if name == "mouthUpperUp" and name not in name_to_index:
            result[:, target_index] = _derive_mouth_upper_up(source_weights, name_to_index)
            continue
        source_index = name_to_index.get(name)
        if source_index is not None:
            result[:, target_index] = source_weights[:, source_index]
    return apply_constraints(np.clip(result, 0.0, 1.0)), source_names, len(frames)


def pseudo_label_emotions(face_values: np.ndarray) -> np.ndarray:
    """Infer FaceRig emotion inputs from BEAT facial blendshape values."""

    values = np.asarray(face_values, dtype=np.float32)
    scores = np.zeros((values.shape[0], len(EMOTION_NAMES)), dtype=np.float32)

    def avg(*names: str) -> np.ndarray:
        columns = [values[:, BLENDSHAPE_NAMES.index(name)] for name in names if name in BLENDSHAPE_NAMES]
        if not columns:
            return np.zeros(values.shape[0], dtype=np.float32)
        return np.mean(np.stack(columns, axis=1), axis=1).astype(np.float32)

    scores[:, EMOTION_NAMES.index("angry")] = avg(
        "browDownLeft",
        "browDownRight",
        "eyeSquintLeft",
        "eyeSquintRight",
        "noseSneerLeft",
        "noseSneerRight",
        "mouthPressLeft",
        "mouthPressRight",
    )
    scores[:, EMOTION_NAMES.index("happy")] = avg(
        "mouthSmileLeft",
        "mouthSmileRight",
        "cheekSquintLeft",
        "cheekSquintRight",
    )
    scores[:, EMOTION_NAMES.index("sad")] = avg(
        "browInnerUp",
        "mouthFrownLeft",
        "mouthFrownRight",
    )
    scores[:, EMOTION_NAMES.index("fear")] = avg(
        "browInnerUp",
        "browOuterUpLeft",
        "browOuterUpRight",
        "eyeWideLeft",
        "eyeWideRight",
        "mouthStretchLeft",
        "mouthStretchRight",
    )
    scores[:, EMOTION_NAMES.index("surprise")] = avg(
        "browInnerUp",
        "browOuterUpLeft",
        "browOuterUpRight",
        "eyeWideLeft",
        "eyeWideRight",
        "mouthUpperUp",
    )
    scores[:, EMOTION_NAMES.index("disgust")] = avg(
        "noseSneerLeft",
        "noseSneerRight",
        "mouthDimpleLeft",
        "mouthDimpleRight",
        "mouthFrownLeft",
        "mouthFrownRight",
    )
    non_neutral = np.max(scores[:, : EMOTION_NAMES.index("neutral")], axis=1)
    scores[:, EMOTION_NAMES.index("neutral")] = 1.0 - non_neutral
    return np.clip(scores, 0.0, 1.0).astype(np.float32)


def _append_clip(
    chunks: dict[str, list[np.ndarray]],
    clip_summaries: list[dict],
    clip: BeatJsonClip,
    json_path: Path,
    sequence_id: int,
    remaining_frames: int,
    config: PrepareConfig,
) -> int:
    face_values, source_names, source_frame_count = load_facerig_sequence(json_path)
    if remaining_frames <= 0:
        return 0
    used_frame_count = min(int(face_values.shape[0]), int(remaining_frames))
    if used_frame_count <= 0:
        return 0
    face_values = face_values[:used_frame_count]
    rows = _rows_from_sequence(face_values, sequence_id, config.fps)
    for key, value in rows.items():
        chunks[key].append(value)
    clip_summaries.append(
        {
            **asdict(clip),
            "local_path": str(json_path),
            "source_frame_count": int(source_frame_count),
            "used_frame_count": int(used_frame_count),
            "trimmed": bool(used_frame_count < source_frame_count),
            "source_name_count": len(source_names),
        }
    )
    return used_frame_count


def _rows_from_sequence(face_values: np.ndarray, sequence_id: int, fps: int) -> dict[str, np.ndarray]:
    previous = np.zeros_like(face_values, dtype=np.float32)
    if face_values.shape[0] > 1:
        previous[1:] = face_values[:-1]
    time_values = np.zeros((face_values.shape[0], 2), dtype=np.float32)
    time_values[:, 0] = 1.0 / float(fps)
    time_values[:, 1] = _time_since_motion_change(face_values, fps)
    style_values = np.repeat(np.asarray([[0.5, 0.5]], dtype=np.float32), face_values.shape[0], axis=0)
    emotion_values = pseudo_label_emotions(face_values)
    x = np.concatenate([emotion_values, previous, time_values, style_values], axis=1).astype(np.float32)
    return {
        "X": x,
        "y": face_values.astype(np.float32),
        "emotion_values": emotion_values,
        "previous_blendshapes": previous.astype(np.float32),
        "current_blendshapes": face_values.astype(np.float32),
        "style_values": style_values,
        "sequence_ids": np.full(face_values.shape[0], sequence_id, dtype=np.int32),
        "frame_ids": np.arange(face_values.shape[0], dtype=np.int32),
    }


def _time_since_motion_change(values: np.ndarray, fps: int) -> np.ndarray:
    result = np.zeros(values.shape[0], dtype=np.float32)
    if values.shape[0] <= 1:
        return result
    deltas = np.abs(np.diff(values, axis=0)).mean(axis=1)
    threshold = max(0.002, float(np.percentile(deltas, 70)) if deltas.size else 0.002)
    last_change = 0
    for frame in range(1, values.shape[0]):
        if deltas[frame - 1] >= threshold:
            last_change = frame
        seconds = (frame - last_change) / float(fps)
        result[frame] = min(1.0, seconds / 5.0)
    return result


def _derive_mouth_upper_up(weights: np.ndarray, name_to_index: dict[str, int]) -> np.ndarray:
    indices = [
        name_to_index[name]
        for name in ("mouthUpperUpLeft", "mouthUpperUpRight")
        if name in name_to_index
    ]
    if not indices:
        return np.zeros(weights.shape[0], dtype=np.float32)
    return np.mean(weights[:, indices], axis=1).astype(np.float32)


def _download_json_clip(clip: BeatJsonClip, raw_dir: Path) -> Path:
    path = raw_dir / clip.json_path
    _download_file(clip.json_path, path)
    return path


def _download_file(repo_path: str, output_path: Path) -> None:
    if Path(repo_path).suffix.lower() != ".json":
        raise ValueError(f"Only JSON download is allowed: {repo_path}")
    if output_path.exists() and output_path.stat().st_size > 0:
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    url = f"{RESOLVE_BASE}/{urllib.parse.quote(repo_path, safe='/')}"
    urllib.request.urlretrieve(url, output_path)


def _empty_chunks() -> dict[str, list[np.ndarray]]:
    return {
        "X": [],
        "y": [],
        "emotion_values": [],
        "previous_blendshapes": [],
        "current_blendshapes": [],
        "style_values": [],
        "sequence_ids": [],
        "frame_ids": [],
    }


def _dataset_from_chunks(chunks: dict[str, list[np.ndarray]]) -> dict[str, np.ndarray]:
    if not chunks["y"]:
        raise ValueError("No usable BEAT facial frames were converted")
    dataset = {key: np.concatenate(values).astype(np.float32) for key, values in chunks.items()}
    dataset["sequence_ids"] = dataset["sequence_ids"].astype(np.int32)
    dataset["frame_ids"] = dataset["frame_ids"].astype(np.int32)
    dataset["emotion_names"] = np.asarray(EMOTION_NAMES)
    dataset["blendshape_names"] = np.asarray(BLENDSHAPE_NAMES)
    return dataset


def _chunk_frame_count(chunks: dict[str, list[np.ndarray]]) -> int:
    return int(sum(item.shape[0] for item in chunks["y"]))


def _check_output_paths(config: PrepareConfig) -> None:
    if config.force:
        return
    existing = [str(path) for path in (config.output_path, config.metadata_path) if path.exists()]
    if existing:
        raise FileExistsError("Output already exists. Use --force to overwrite: " + ", ".join(existing))


def _validate_prepare_config(config: PrepareConfig) -> None:
    if config.target_frames <= 0:
        raise ValueError("target_frames must be greater than 0")
    if config.target_frames > MAX_TARGET_FRAMES:
        raise ValueError(f"Refusing to prepare more than {MAX_TARGET_FRAMES} frames")
    if config.fps <= 0:
        raise ValueError("fps must be greater than 0")
    if config.max_downloaded_json <= 0:
        raise ValueError("max_downloaded_json must be greater than 0")


def _json_config(config: PrepareConfig) -> dict:
    data = asdict(config)
    for key, value in list(data.items()):
        if isinstance(value, Path):
            data[key] = str(value)
    return data


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-frames", type=int, default=TARGET_FRAMES_DEFAULT)
    parser.add_argument("--output", default=str(ROOT / "data" / "processed" / "beat_facerig_200k.npz"))
    parser.add_argument(
        "--metadata",
        default=str(ROOT / "data" / "processed" / "beat_facerig_200k_metadata.json"),
    )
    parser.add_argument("--raw-dir", default=str(ROOT / "data" / "raw" / "beat_facerig_200k"))
    parser.add_argument("--start-speaker", type=int, default=1)
    parser.add_argument("--end-speaker", type=int, default=30)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--max-downloaded-json", type=int, default=DEFAULT_MAX_DOWNLOADED_JSON)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    main()
