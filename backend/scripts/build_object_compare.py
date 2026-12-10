"""Build the portable Kaggle comparison notebook; sync its worker into the image set."""

import json
from pathlib import Path
import shutil

BACKEND = Path(__file__).resolve().parents[1]


def build():
    cells = []

    def add(kind, source):
        cell = dict(
            cell_type=kind,
            metadata={},
            source=(source.strip() + "\n").splitlines(keepends=True),
        )
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)

    add(
        "markdown",
        """
# 12 · Compare objects

So sánh **YOLOE-26x-seg** và **Detic ConvNeXt-T (LVIS + COCO + ImageNet-21K)** trên cùng ảnh,
cùng vocabulary 618 nhãn, FP32 và giới hạn cạnh dài. Hai model chạy lần lượt trên
cùng GPU để không tranh VRAM. Có bbox, mask, số lượng theo class và thời gian sau warm-up.

1. Upload folder `data/object-image` thành Kaggle Dataset, rồi Add Input vào notebook.
2. Bật GPU và Internet. Đây là notebook thử riêng, không chạy trong phiên vLLM.
3. Chạy các cell theo thứ tự. Cài trực tiếp vào Python Kaggle, không tạo venv.

Notebook dùng worker nằm **trong dataset đã chuẩn bị**, không clone repo ứng dụng
nên không phụ thuộc code chưa push lên GitHub. Detic/Detectron2 được tải từ upstream
với commit cố định. Bước build Detectron2 có thể mất vài phút; log hiển thị trực tiếp.

Ảnh được chọn để kiểm tra bằng mắt, chưa có ground truth bbox/mask. Không suy ra mAP
hoặc kết luận model tốt hơn từ số lượng detection hay confidence.
""",
    )
    add("markdown", "## 1 · Cấu hình")
    add(
        "code",
        """
from pathlib import Path

INPUT_DIR = None  # Tự tìm dataset object-image; hoặc điền Path('/kaggle/input/...').
WORK = Path("/kaggle/working/object-compare")
IMAGE_SIZE = 960  # Cạnh dài; cả hai model giữ tỷ lệ ảnh.
MAX_DETECTIONS = 300
RUN_YOLO = True  # False nếu muốn giữ kết quả YOLOE đã chạy trước đó.
RAW_THRESHOLD = 0.05  # Giữ detection thấp để chỉnh ngưỡng xem lại mà không chạy model.
YOLO_THRESHOLD = 0.25
DETIC_THRESHOLD = 0.25  # Confidence của hai model không được hiệu chuẩn giống nhau.
FOCUS_LABELS = [
    "straw", "drinking glass", "cup", "bottle",
    "paraglider", "parachute", "person", "bicycle", "helmet", "chair",
]

YOLO_CHECKPOINT = "yoloe-26x-seg.pt"
DETIC_CHECKPOINT_URL = (
    "https://dl.fbaipublicfiles.com/detic/"
    "Detic_LCOCOI21k_CLIP_CXT21k_640b32_4x_ft4x_max-size.pth"
)
DETIC_COMMIT = "436cda2a2347df60a7c66daca0e8c59f93dc5e79"
DETECTRON_COMMIT = "120de07ce38535a4ad7de8b0d88112a6d4f693c5"
""",
    )
    add("markdown", "## 2 · Tìm dataset và xem ảnh gốc")
    add(
        "code",
        """
import hashlib
import json
import os
import subprocess
import sys

from IPython.display import display
from PIL import Image

if INPUT_DIR is None:
    candidates = [
        path.parent for path in Path("/kaggle/input").rglob("manifest.json")
        if (path.parent / "compare_objects.py").is_file()
        and (path.parent / "vocabulary.txt").is_file()
    ]
    if len(candidates) != 1:
        raise RuntimeError(f"Set INPUT_DIR explicitly; found {len(candidates)} matching datasets")
    INPUT_DIR = candidates[0]
INPUT_DIR = Path(INPUT_DIR).resolve()
WORK = Path(WORK).resolve()
if WORK.is_relative_to(Path("/kaggle/input")):
    raise ValueError("WORK phải nằm dưới /kaggle/working; INPUT_DIR mới là dataset chỉ đọc")
WORK.mkdir(parents=True, exist_ok=True)
OUTPUT = WORK / "results"
WORKER_TEMPLATE = INPUT_DIR / "compare_objects.py"
VOCABULARY = INPUT_DIR / "vocabulary.txt"
for path in (WORKER_TEMPLATE, VOCABULARY, INPUT_DIR / "manifest.json"):
    if not path.is_file():
        raise FileNotFoundError(f"Upload the complete object-image folder: {path}")

def prepare_worker(template, target):
    # Cập nhật worker từ dataset SwinB cũ, không cần upload lại dataset ảnh.
    source = template.read_text(encoding="utf-8")
    old_configs = (
        "Detic_LI_CLIP_SwinB_896b32_4x_ft4x_max-size.yaml",
        "Detic_LCOCOI21k_CLIP_SwinB_896b32_4x_ft4x_max-size.yaml",
    )
    new = "Detic_LCOCOI21k_CLIP_CXT21k_640b32_4x_ft4x_max-size.yaml"
    if not any(config in source for config in (*old_configs, new)):
        raise ValueError("Worker không khớp phiên bản notebook")
    for old in old_configs:
        source = source.replace(old, new)
    if "cfg.MODEL.TIMM.PRETRAINED = False" not in source:
        source = source.replace(
            "        cfg.FP16 = False",
            "        cfg.FP16 = False" + chr(10) + "        cfg.MODEL.TIMM.PRETRAINED = False",
        )
    if "cfg.MODEL.DYNAMIC_CLASSIFIER = False" not in source:
        if source.count("cfg.freeze()") != 1:
            raise ValueError("Không tìm thấy cấu hình Detic cần cập nhật")
        source = source.replace(
            "cfg.freeze()",
            "cfg.MODEL.DYNAMIC_CLASSIFIER = False" + chr(10) + "        cfg.freeze()",
        )
    compile(source, str(target), "exec")
    target.write_text(source, encoding="utf-8")
    return target


WORKER = prepare_worker(WORKER_TEMPLATE, WORK / "compare_objects.py")

manifest = json.loads((INPUT_DIR / "manifest.json").read_text(encoding="utf-8"))
for item in manifest:
    path = INPUT_DIR / item["file"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"]:
        raise ValueError(f"Input differs from selected keyframe: {path.name}")
    print(item["file"], "|", item["note"])
    with Image.open(path) as image:
        preview = image.copy()
        preview.thumbnail((900, 500))
        display(preview)
print("Dataset:", INPUT_DIR)
""",
    )
    add(
        "markdown",
        """
## 3 · Cài thư viện vào Kaggle

Giữ nguyên bộ Torch/Torchvision do Kaggle cung cấp. Detectron2 được build với bộ đó.
Các worker chạy bằng process mới để dùng dependencies vừa cài; không cần import model
trong kernel notebook. Log setup lưu ở `setup.log`, đồng thời hiển thị trong cell.
""",
    )
    add(
        "code",
        """
from importlib.metadata import version

ENV = {**os.environ, "PYTHONUNBUFFERED": "1", "MAX_JOBS": "2", "MPLBACKEND": "Agg"}
CONSTRAINTS = WORK / "torch-constraints.txt"
CONSTRAINTS.write_text(
    "\\n".join(f"{name}=={version(name)}" for name in ("torch", "torchvision")) + "\\n"
)

def run(command, cwd=None):
    with (WORK / "setup.log").open("a", encoding="utf-8") as log:
        process = subprocess.Popen(
            [str(value) for value in command], cwd=cwd, env=ENV,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
        )
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            if process.wait():
                raise RuntimeError(f"Command failed; see {WORK / 'setup.log'}")
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            process.stdout.close()

run([
    sys.executable, "-m", "pip", "install", "--no-cache-dir", "-c", CONSTRAINTS,
    "numpy>=1.26,<2", "opencv-python>=4.9,<4.12", "pillow>=10,<13",
    "ultralytics==8.4.228", "timm==0.6.13", "lvis", "nltk", "mss",
    "ninja", "wheel", "setuptools<81", "tqdm", "ipywidgets", "pandas",
    "ftfy", "regex", "scikit-learn",
    "git+https://github.com/ultralytics/CLIP.git@7ffa84b3bfa40c42ecc1c77147a855e69cb2dd40",
])

def checkout(url, folder, commit):
    if not folder.exists():
        run(["git", "clone", "--filter=blob:none", url, folder])
    run(["git", "checkout", "--detach", commit], cwd=folder)

DETECTRON = WORK / "detectron2"
DETIC = WORK / "Detic"
checkout("https://github.com/facebookresearch/detectron2.git", DETECTRON, DETECTRON_COMMIT)
checkout("https://github.com/facebookresearch/Detic.git", DETIC, DETIC_COMMIT)
run(["git", "submodule", "update", "--init", "--recursive"], cwd=DETIC)

def patch_detic_timm(detic):
    # Pinned timm 0.6.13 renamed the model builder's default_cfg argument.
    path = detic / "detic/modeling/backbone/timm.py"
    source = path.read_text(encoding="utf-8")
    old, new = "default_cfg=cfg,", "pretrained_cfg=cfg,"
    if old not in source and new not in source:
        raise ValueError("Unexpected Detic ConvNeXt builder; cannot apply timm compatibility fix")
    source = source.replace(old, new)
    signature = "def convnext_tiny_21k(pretrained=False, **kwargs):"
    consume = '    kwargs.pop("pretrained_cfg", None)'
    if consume not in source:
        if source.count(signature) != 1:
            raise ValueError("Unexpected ConvNeXt factory signature")
        source = source.replace(signature, signature + chr(10) + consume)
    compile(source, str(path), "exec")
    path.write_text(source, encoding="utf-8")
    print("Detic ConvNeXt: timm pretrained_cfg compatibility ready", flush=True)

patch_detic_timm(DETIC)
run([
    sys.executable, "-m", "pip", "install", "--no-build-isolation",
    "-c", CONSTRAINTS, "-e", DETECTRON,
])

ENV["PYTHONPATH"] = os.pathsep.join([str(DETIC), str(DETIC / "third_party/CenterNet2")])
run([
    sys.executable, "-c",
    "import torch, torchvision; from detectron2 import _C; "
    "from centernet.config import add_centernet_config; "
    "from detic.config import add_detic_config; "
    "assert torch.cuda.is_available(), 'Enable Kaggle GPU'; "
    "print('GPU:', torch.cuda.get_device_name(0)); "
    "print('Torch:', torch.__version__, '| Torchvision:', torchvision.__version__)",
], cwd=DETIC)
""",
    )
    add("markdown", "## 4 · Tải checkpoint Detic")
    add(
        "code",
        """
import urllib.request

from tqdm.notebook import tqdm

MODELS = WORK / "models"
MODELS.mkdir(exist_ok=True)
DETIC_CHECKPOINT = MODELS / "Detic_LCOCOI21k_CLIP_CXT21k_640b32_4x_ft4x_max-size.pth"
if not DETIC_CHECKPOINT.is_file():
    partial = DETIC_CHECKPOINT.with_suffix(".partial")
    with urllib.request.urlopen(DETIC_CHECKPOINT_URL, timeout=120) as response:
        size = int(response.headers.get("Content-Length") or 0)
        with partial.open("wb") as destination, tqdm(
            total=size or None, desc="Download Detic", unit="B", unit_scale=True,
        ) as progress:
            for chunk in iter(lambda: response.read(4 * 1024 * 1024), b""):
                destination.write(chunk)
                progress.update(len(chunk))
        if size and partial.stat().st_size != size:
            raise RuntimeError("Incomplete checkpoint download")
    partial.replace(DETIC_CHECKPOINT)
print("Detic checkpoint:", DETIC_CHECKPOINT)

# Legacy official checkpoints require full loading in PyTorch >= 2.6.
# This setting applies only to the fresh workers loading the official checkpoints above.
ENV["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
""",
    )
    add(
        "markdown",
        """
## 5 · Chạy cả hai model

YOLOE trước, Detic sau, cùng GPU 0. Mỗi model warm-up một lần rồi đo riêng từng ảnh.
Thời gian gồm đọc/preprocess ảnh, inference và đưa mask về CPU; không gồm tải model,
tính text embedding, ghi file và vẽ ảnh. Kiến trúc/preprocessing vẫn khác nhau.
Progress và log từng ảnh xuất trực tiếp. Không upload Drive và không ghi vào corpus.
""",
    )
    add(
        "code",
        """
for model, checkpoint in (
    ("yoloe", YOLO_CHECKPOINT),
    ("detic", str(DETIC_CHECKPOINT)),
):
    if model == "yoloe" and not RUN_YOLO:
        for item in manifest:
            if not (OUTPUT / "yoloe" / Path(item["file"]).stem / "predictions.json").is_file():
                raise FileNotFoundError("Thiếu kết quả YOLOE cũ; đặt RUN_YOLO = True")
        continue
    print(f"\\n=== {model.upper()} ===", flush=True)
    run([
        sys.executable, "-u", WORKER,
        "--model", model,
        "--images", INPUT_DIR,
        "--output", OUTPUT,
        "--vocabulary", VOCABULARY,
        "--checkpoint", checkpoint,
        "--detic", DETIC,
        "--size", IMAGE_SIZE,
        "--threshold", RAW_THRESHOLD,
        "--max-detections", MAX_DETECTIONS,
    ], cwd=MODELS)
""",
    )
    add(
        "markdown",
        """
## 6 · Xem grounding cạnh nhau

Trái: YOLOE. Phải: Detic. Hàng trên: tất cả class, hàng dưới: các class cần soi.
Cùng class dùng cùng màu ở cả hai bên. Bấm ảnh report để xem độ phân giải gốc.

Có thể đổi ngưỡng riêng trong cell rồi chạy lại cell này, không chạy lại inference.
Ngưỡng hiển thị phải >= RAW_THRESHOLD. CSV targets có cột trống để bạn ghi đúng/sót
bằng mắt. Dù lượn dùng nhãn `paraglider`; giữ `parachute` riêng để thấy nhầm class.
Vocab này được thay classifier cho Detic, nên không phải thiết lập benchmark LVIS gốc.
""",
    )
    add(
        "code",
        """
import csv
import html

from IPython.display import HTML, Image as DisplayImage

if min(YOLO_THRESHOLD, DETIC_THRESHOLD) < RAW_THRESHOLD:
    raise ValueError("Display thresholds must be >= RAW_THRESHOLD")

# Tạo report trong process mới để tránh NumPy cũ còn trong kernel.
report_code = '''
import importlib.util
import json
import sys

worker, images, output, yolo, detic, focus = sys.argv[1:]
spec = importlib.util.spec_from_file_location("object_compare_report", worker)
comparison = importlib.util.module_from_spec(spec)
spec.loader.exec_module(comparison)
comparison.make_report(
    images, output,
    yolo_threshold=float(yolo),
    detic_threshold=float(detic),
    focus=json.loads(focus),
)
'''
subprocess.run(
    [
        sys.executable, "-u", "-c", report_code,
        str(WORKER), str(INPUT_DIR), str(OUTPUT),
        str(YOLO_THRESHOLD), str(DETIC_THRESHOLD), json.dumps(FOCUS_LABELS),
    ],
    env=ENV,
    check=True,
)

with (OUTPUT / "comparison/summary.csv").open(encoding="utf-8") as stream:
    rows = list(csv.reader(stream))
table = "".join(
    "<tr>" + "".join(f"<td>{html.escape(value)}</td>" for value in row) + "</tr>"
    for row in rows
)
display(HTML("<table border='1'>" + table + "</table>"))
for path in sorted((OUTPUT / "comparison").glob("*.jpg")):
    print(path.name)
    display(DisplayImage(filename=str(path), width=1600))
print("HTML:", OUTPUT / "comparison/index.html")
print("CSV:", OUTPUT / "comparison/targets.csv")
""",
    )
    add("markdown", "## 7 · Đóng gói kết quả")
    add(
        "code",
        """
import shutil

archive = shutil.make_archive(str(WORK / "object-comparison"), "zip", OUTPUT)
print("Download from Kaggle Output:", archive)
""",
    )
    add(
        "markdown",
        """
Nguồn: [Detic checkpoint/model zoo](https://github.com/facebookresearch/Detic/blob/main/docs/MODEL_ZOO.md),
[Detic custom vocabulary demo](https://github.com/facebookresearch/Detic/blob/main/demo.py),
[YOLOE](https://docs.ultralytics.com/models/yoloe/).
""",
    )
    notebook = dict(
        cells=cells,
        metadata=dict(
            kernelspec=dict(display_name="Python 3", language="python", name="python3"),
            language_info=dict(name="python"),
            accelerator="GPU",
        ),
        nbformat=4,
        nbformat_minor=5,
    )
    target = BACKEND / "notebooks/12_compare_object.ipynb"
    target.write_text(
        json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    dataset = BACKEND.parent / "data/object-image"
    if dataset.is_dir():
        shutil.copy2(
            BACKEND / "scripts/compare_objects.py", dataset / "compare_objects.py"
        )
    print(target)


if __name__ == "__main__":
    build()
