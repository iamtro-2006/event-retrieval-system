"""Per-video object ZIPs; Drive folders match the existing embedding layout."""

from pathlib import Path
import csv
import json
import shutil
import zipfile


def video_ids(dataset, start, end):
    if dataset.lower() == "mvk":
        # Checkpoint ranges use positions in the sorted Drive inventory, including gaps.
        catalog = Path(__file__).resolve().parents[1] / "configs/mvk_groups.json"
        groups = json.loads(catalog.read_text(encoding="utf-8"))
        ids = sorted(f"{group}_{i:06d}" for group, (last, missing) in groups.items()
                     for i in range(1, last + 1) if i not in missing)
        if type(start) is not int or type(end) is not int or not 1 <= start <= end <= len(ids):
            raise ValueError("Invalid MVK video range")
        return ids[start - 1:end]
    if dataset.lower() not in ("v3c", "lhe"):
        raise ValueError(f"Unknown dataset: {dataset}")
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


class PackedMasks:
    """One compressed, little-endian mask archive per video."""

    def __init__(self, root, dataset, video):
        self.target = Path(root) / "masks" / dataset / f"{video}.npz"
        self.output = Path(root) / "objects" / dataset / f"{video}.json"
        self.dataset = dataset
        self.video = video
        self.frames = {}
        self.bits = bytearray()
        self.offsets = [0]
        self.ids = []
        self.shapes = []

    def append(self, frame, instance, mask):
        import numpy as np

        if mask.ndim != 2:
            raise ValueError("Expected a two-dimensional mask")
        self.bits.extend(np.packbits(mask, bitorder="little").tobytes())
        self.offsets.append(len(self.bits))
        self.ids.append((frame, instance))
        self.shapes.append(mask.shape)
        return len(self.ids) - 1

    def add_frame(self, document):
        key = document["keyframe_id"]
        name = f"{key:06d}"
        if name in self.frames or (document["dataset"], document["video_id"]) != (self.dataset, self.video):
            raise ValueError(f"Duplicate or mismatched frame {name}")
        for obj in document["objects"]:
            index = obj.pop("mask_index")
            if not 0 <= index < len(self.ids) or self.ids[index] != (key, obj["id"]):
                raise ValueError(f"Invalid mask index for frame {name}")
            obj.pop("mask", None)
            obj["mask_index"] = index
        size = document["image_size"]
        if any(type(size[k]) is not int or size[k] <= 0 for k in ("width", "height")):
            raise ValueError(f"Invalid image size for {name}")
        self.frames[name] = {
            "image_size": size,
            "objects": document["objects"],
            "counts": [row for row in document["counts"] if row["total"] > 0],
        }

    def save(self):
        import numpy as np

        if not self.frames:
            raise ValueError(f"No frames for {self.video}")
        self.output.parent.mkdir(parents=True, exist_ok=True)
        pending = self.output.with_suffix(".json.partial")
        with pending.open("w", encoding="utf-8") as stream:
            stream.write("{\n")
            for i, (key, frame) in enumerate(self.frames.items()):
                if i:
                    stream.write(",\n")
                stream.write(f'  "{key}": {{\n')
                stream.write('    "image_size": ')
                json.dump(frame["image_size"], stream, allow_nan=False)
                for field in ("objects", "counts"):
                    stream.write(",\n")
                    stream.write(f'    "{field}": [')
                    for j, item in enumerate(frame[field]):
                        stream.write(",\n      " if j else "\n      ")
                        json.dump(item, stream, ensure_ascii=False, allow_nan=False)
                    stream.write("\n    ]" if frame[field] else "]")
                stream.write("\n  }")
            stream.write("\n}\n")
        self.target.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.target.with_suffix(".npz.partial")
        with tmp.open("wb") as stream:
            np.savez_compressed(
                stream, bits=np.frombuffer(self.bits, dtype=np.uint8),
                offsets=np.asarray(self.offsets, dtype=np.int64),
                ids=np.asarray(self.ids, dtype=np.int32).reshape(-1, 2),
                shapes=np.asarray(self.shapes, dtype=np.int32).reshape(-1, 2),
            )
        tmp.replace(self.target)
        pending.replace(self.output)
        return self.output, self.target


def split_object_zip(archive, output, dataset, video):
    """Convert legacy objects without materializing PNGs on disk."""
    import io
    import numpy as np
    from PIL import Image

    packed = PackedMasks(output, dataset, video)
    prefix = f"{video}/objects/"
    with zipfile.ZipFile(archive) as src:
        names = src.namelist()
        docs = sorted(n for n in names if n.startswith(prefix) and n.endswith(".json"))
        if not docs or len(names) != len(set(names)):
            raise ValueError(f"Missing JSON or duplicate members in {archive}")
        for name in docs:
            doc = json.loads(src.read(name))
            frame = doc["keyframe_id"]
            if (doc["dataset"], doc["video_id"], name) != (dataset, video, f"{prefix}{frame:06d}.json"):
                raise ValueError(f"Wrong frame identity: {name}")
            if "mask_archive" in doc:
                raise ValueError(f"Already converted: {name}")
            for obj in doc["objects"]:
                instance = int(obj["id"])
                member = f"{video}/masks/{frame:06d}/{instance}.png"
                if obj["mask"] != f"masks/{dataset}/{video}/{frame:06d}/{instance}.png":
                    raise ValueError(f"Unexpected mask reference in {name}")
                with Image.open(io.BytesIO(src.read(member))) as im:
                    if im.size != (doc["image_size"]["width"], doc["image_size"]["height"]):
                        raise ValueError(f"Mask dimensions differ: {member}")
                    obj["mask_index"] = packed.append(frame, instance, np.asarray(im.convert("L")))
            packed.add_frame(doc)
    return packed.save()


def compress_keyframe_zip(archive, output, video, quality=75, method=2):
    import io
    import re
    from PIL import Image

    target = output / f"{video}.zip"
    with zipfile.ZipFile(archive) as src, zipfile.ZipFile(target, "w") as dst:
        names = [m.filename for m in src.infolist() if not m.is_dir()]
        if not names or len(names) != len(set(names)):
            raise ValueError(f"Empty or duplicate keyframes: {archive}")
        for name in names:
            if not re.fullmatch(r"\d{6}\.jpg", name):
                raise ValueError(f"Invalid frame name: {name}")
            with Image.open(io.BytesIO(src.read(name))) as im:
                buffer = io.BytesIO()
                im.convert("RGB").save(buffer, "WEBP", quality=quality, method=method)
                dst.writestr(name[:-4] + ".webp", buffer.getvalue())
    return (target,)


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
