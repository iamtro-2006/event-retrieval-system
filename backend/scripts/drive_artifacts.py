"""Per-video object ZIPs; Drive folders match the existing embedding layout."""

from pathlib import Path
import csv
import json
import shutil
import zipfile


def video_ids(dataset, start, end):
    maximum = 28450 if dataset.upper() == "V3C" else 75
    if (
        type(start) is not int
        or type(end) is not int
        or not 1 <= start <= end <= maximum
    ):
        raise ValueError("Invalid inclusive video range")
    return [
        f"{i:05d}" if dataset.upper() == "V3C" else f"LHE{i:02d}"
        for i in range(start, end + 1)
    ]


def unpack_objects(archive, data, dataset, video, *, verify=True):
    data = Path(data).resolve()
    with zipfile.ZipFile(archive) as bundle:
        if verify and bundle.testzip():
            raise ValueError("Corrupt object archive")
        for member in bundle.infolist():
            if member.is_dir():
                continue
            parts = member.filename.split("/")
            if (
                "\\" in member.filename
                or ".." in parts
                or len(parts) < 3
                or parts[0] != video
            ):
                raise ValueError(
                    "Object ZIP must contain <video>/objects or <video>/masks"
                )
            if (member.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError("Symlinks are not accepted")
            kind = parts[1]
            if kind not in ("objects", "masks"):
                raise ValueError("Unexpected object artifact")
            target = (data / kind / dataset / video / Path(*parts[2:])).resolve()
            if not target.is_relative_to(data / kind / dataset / video):
                raise ValueError("Unsafe object archive path")
            target.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(member) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output)


def package_objects(data, dataset, video, output):
    data = Path(data)
    from src.object_extraction.schema import validate, SUPPORTED_OBJECT_ENGINES
    from scripts.keyframe_artifacts import validate_frame_reference
    from src.retrieval.segment_data import keyframe_map_folder
    from PIL import Image

    manifest = data / "objects" / dataset / "manifest.json"
    if (
        not manifest.is_file()
        or json.loads(manifest.read_text()).get("engine") not in SUPPORTED_OBJECT_ENGINES
    ):
        raise ValueError("Complete supported object extraction before packaging object ZIPs")
    with (keyframe_map_folder(data, dataset) / f"{video}.csv").open(
        encoding="utf-8-sig"
    ) as stream:
        frames = list(csv.DictReader(stream))
    if not frames:
        raise ValueError(f"{video}: empty keyframe map")
    expected = {f"{int(row['keyframe_id']):06d}.json" for row in frames}
    if {
        p.name for p in (data / "objects" / dataset / video).glob("*.json")
    } != expected:
        raise ValueError(
            "Object JSON files do not match keyframe map; finish extraction before packaging"
        )
    for frame in frames:
        key = int(frame["keyframe_id"])
        path = data / "objects" / dataset / video / f"{key:06d}.json"
        document = validate(json.loads(path.read_text(encoding="utf-8")))
        if (document["dataset"], document["video_id"], document["keyframe_id"]) != (
            dataset,
            video,
            key,
        ):
            raise ValueError("Object identity differs from packaging range")
        validate_frame_reference(document, frame)
        for obj in document["objects"]:
            mask = (data / obj["mask"]).resolve()
            if not mask.is_relative_to((data / "masks").resolve()):
                raise ValueError("Mask escapes data root")
            with Image.open(mask) as image:
                if image.size != (
                    document["image_size"]["width"],
                    document["image_size"]["height"],
                ):
                    raise ValueError("Mask dimensions differ from keyframe")
    output = Path(output)
    temporary = output.with_suffix(".zip.partial")
    with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_STORED) as bundle:
        manifest = data / "objects" / dataset / "manifest.json"
        if manifest.is_file():
            bundle.write(manifest, f"{video}/objects/extraction.meta")
        for kind in ("objects", "masks"):
            folder = data / kind / dataset / video
            for file in sorted(folder.rglob("*")):
                if file.is_file():
                    if file.name.endswith((".partial", ".tmp")):
                        raise ValueError(
                            "Incomplete extraction artifacts; finish extraction before packaging"
                        )
                    bundle.write(
                        file, f"{video}/{kind}/{file.relative_to(folder).as_posix()}"
                    )
    temporary.replace(output)
