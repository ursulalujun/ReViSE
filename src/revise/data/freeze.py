"""Export explicitly selected LeRobot v3 episodes without shipping shared shards."""

import argparse
import hashlib
import io
import json
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import yaml
from PIL import Image

from revise.data.video import rgb_frames, write_lossless_video
from revise.libero.common import atomic_write_json, file_sha256


CAMERAS = {
    "head": ("observation.images.top_head", "image"),
    "wrist": ("observation.images.hand_left", "wrist_image"),
}


def _metadata(root):
    files = sorted((root / "meta/episodes").rglob("*.parquet"))
    return {
        row["episode_index"]: row
        for path in files
        for row in pq.read_table(path).to_pylist()
    }


def _existing(directory, requested, source_digest):
    receipt_path = directory / "episode.json"
    if not receipt_path.is_file():
        return None
    receipt = json.loads(receipt_path.read_text())
    if (
        receipt["source_metadata_sha256"] != source_digest
        or receipt["selection"] != requested
    ):
        raise ValueError(
            f"Existing frozen episode was generated from another selection: {directory}"
        )
    if not all((directory / name).is_file() for name in receipt["files"]):
        raise ValueError(f"Existing episode is incomplete: {directory}")
    return receipt


def _read_shard(path, columns, wanted):
    parquet = pq.ParquetFile(path)
    selected = {key: [] for key in wanted}
    for group in range(parquet.num_row_groups):
        ids = np.asarray(parquet.read_row_group(group, columns=["episode_index"])[0])
        present = wanted.intersection(np.unique(ids))
        if not present:
            continue
        table = parquet.read_row_group(group, columns=columns)
        for key in present:
            selected[key].extend(table.filter(ids == key).to_pylist())
    return selected


def _destination(output, relative):
    relative = Path(relative)
    if relative.is_absolute() or not (output / relative).resolve().is_relative_to(
        output.resolve()
    ):
        raise ValueError(f"Unsafe export key: {relative}")
    return output / relative


def _image_rows(rows, key):
    for row in rows:
        value = row[key]
        if not value.get("bytes"):
            raise ValueError("Expected embedded image bytes in the source dataset")
        with Image.open(io.BytesIO(value["bytes"])) as image:
            yield np.asarray(image.convert("RGB"))


def _write_episode(row, source, columns, metadata, info, selection, output, digest):
    directory = _destination(output, selection["key"])
    existing = _existing(directory, selection, digest)
    if existing is not None:
        return existing
    if not row or [item["frame_index"] for item in row] != list(
        range(metadata["length"])
    ):
        raise ValueError(f"Frame order or length mismatch for {selection['key']}")
    start, end = selection.get("start", 0), selection.get("end", len(row))
    if not 0 <= start < end <= len(row):
        raise ValueError(f"Invalid half-open training range {start}:{end}")
    if selection["role"] == "relabel" and end - start < 10:
        raise ValueError("Relabeled episode has no complete action window")
    fps = info["fps"]
    states = np.asarray([item[columns[0]] for item in row[start:end]], dtype=np.float32)
    actions = np.asarray(
        [item[columns[1]] for item in row[start:end]], dtype=np.float32
    )
    if states.shape != (len(states), 8) or actions.shape != (len(states), 7):
        raise ValueError(
            f"Unexpected LIBERO state/action dimensions for {selection['key']}"
        )
    directory.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".export-", dir=directory.parent) as temp:
        temp = Path(temp)
        np.savez(temp / "values.npz", states=states, actions=actions)
        rgb_digests = {}
        for name, aliases in CAMERAS.items():
            feature = next(alias for alias in aliases if alias in info["features"])
            if info["features"][feature]["dtype"] == "video":
                stem = f"videos/{feature}/"
                epoch = metadata[stem + "from_timestamp"]
                first = round(epoch * fps) + start
                video = source / info["video_path"].format(
                    video_key=feature,
                    chunk_index=metadata[stem + "chunk_index"],
                    file_index=metadata[stem + "file_index"],
                )
                frames = rgb_frames(video, first, len(states), fps)
            else:
                frames = _image_rows(row[start:end], feature)
            rgb_digests[name] = write_lossless_video(temp / f"{name}.mkv", frames, fps)
        receipt = {
            "selection": selection,
            "source_metadata_sha256": digest,
            "instruction": selection.get("instruction", metadata["tasks"][0]),
            "fps": fps,
            "frames": len(states),
            "bounded": selection["role"] == "relabel",
            "rgb_sha256": rgb_digests,
            "files": {path.name: file_sha256(path) for path in sorted(temp.iterdir())},
        }
        atomic_write_json(temp / "episode.json", receipt)
        temp.rename(directory)
    return receipt


def freeze_repo(job, output):
    source = Path(job["source"])
    info = json.loads((source / "meta/info.json").read_text())
    if info["codebase_version"] != "v3.0" or info["robot_type"] != "franka_libero":
        raise ValueError(f"Not a LIBERO LeRobot v3 dataset: {source}")
    metadata = _metadata(source)
    digest = hashlib.sha256((source / "meta/info.json").read_bytes())
    for path in sorted((source / "meta/episodes").rglob("*.parquet")):
        digest.update(path.read_bytes())
    digest = digest.hexdigest()
    features = info["features"]
    columns = [
        "observation.state" if "observation.state" in features else "state",
        "action" if "action" in features else "actions",
    ]
    read_columns = (
        columns
        + ["frame_index"]
        + [
            alias
            for aliases in CAMERAS.values()
            for alias in aliases
            if alias in features and features[alias]["dtype"] == "image"
        ]
    )
    grouped = {}
    receipts = {}
    for selection in job["episodes"]:
        episode = selection["episode_index"]
        registration = metadata[episode]
        prior = _existing(_destination(output, selection["key"]), selection, digest)
        if prior is not None:
            receipts[episode] = prior
            continue
        shard = source / info["data_path"].format(
            chunk_index=registration["data/chunk_index"],
            file_index=registration["data/file_index"],
        )
        grouped.setdefault(shard, {})[episode] = selection
    for shard, requests in grouped.items():
        sequences = _read_shard(shard, read_columns, set(requests))
        for episode, selection in requests.items():
            receipts[episode] = _write_episode(
                sequences[episode],
                source,
                columns,
                metadata[episode],
                info,
                selection,
                output,
                digest,
            )
    return [receipts[selection["episode_index"]] for selection in job["episodes"]]


def freeze_vqa(sources, output):
    result = []
    for source in sources:
        image_root = Path(source["data_root"]).resolve()
        kind = source["coordinate_annotation"]["type"]
        rows = []
        for item in json.loads(Path(source["json_path"]).read_text()):
            relative = Path(item["image"])
            original = (image_root / relative).resolve()
            if not original.is_relative_to(image_root) or relative.is_absolute():
                raise ValueError(
                    "Image path must be relative and contained by the source root"
                )
            destination = output / "vqa/images" / relative
            if not destination.is_file():
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(original, destination)
            rows.append({key: item[key] for key in ("id", "image", "conversations")})
        relative = f"vqa/{kind}.json"
        atomic_write_json(output / relative, rows)
        result.append(
            {
                "json_path": relative,
                "data_root": "vqa/images",
                "sampling_strategy": "all",
                "coordinate_annotation": source["coordinate_annotation"],
                "count": len(rows),
            }
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parsed = parser.parse_args()
    spec = yaml.safe_load(parsed.selection.read_text())
    parsed.output.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=parsed.workers) as executor:
        episodes = [
            episode
            for group in executor.map(
                lambda job: freeze_repo(job, parsed.output), spec["action"]
            )
            for episode in group
        ]
    datasets = freeze_vqa(spec["vqa"], parsed.output)
    atomic_write_json(
        parsed.output / "manifest.json",
        {"version": 1, "action": episodes, "vqa": datasets},
    )
    with (parsed.output / "SHA256SUMS").open("w") as stream:
        for path in sorted(parsed.output.rglob("*")):
            if path.is_file() and path.name != "SHA256SUMS":
                stream.write(
                    f"{file_sha256(path)}  {path.relative_to(parsed.output)}\n"
                )
    print(
        f"Frozen {len(episodes)} action episodes and {sum(source['count'] for source in datasets)} VQA records"
    )


if __name__ == "__main__":
    main()
