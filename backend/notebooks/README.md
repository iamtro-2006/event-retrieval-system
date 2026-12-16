# Notebooks

## So sánh object trên bộ ảnh nhỏ

[`12_compare_object.ipynb`](12_compare_object.ipynb) chạy YOLOE-26x-seg và Detic
ConvNeXt-T (LVIS + COCO + ImageNet-21K) lần lượt trên cùng GPU. Upload toàn bộ folder
`data/object-image` thành Kaggle Dataset rồi Add Input; bộ này gồm 5 keyframe gốc,
manifest nguồn, vocabulary 618 nhãn và worker portable. Notebook không clone repo
ứng dụng, cài trực tiếp vào Python Kaggle và pin commit Detic/Detectron2. Bước build
Detectron2 và GPU inference cần kiểm tra trong Kaggle; test CPU chỉ xác nhận
schema, mask/report, threshold và notebook compile.

Notebook compare sửa lời gọi builder ConvNeXt của Detic từ `default_cfg` sang
`pretrained_cfg` để khớp `timm==0.6.13`, đồng thời lấy `pretrained_cfg` khỏi
`kwargs` mà factory của timm truyền vào để tránh truyền trùng tham số. Tắt tải pretrained backbone riêng vì
checkpoint Detic đã chứa weights backbone; đây vẫn là checkpoint LVIS+COCO+IN21K.

Kết quả gồm bbox/mask cạnh nhau, thời gian sau warm-up, `summary.csv`, `targets.csv`
và report HTML. Hai ngưỡng hiển thị chỉnh riêng, tái sử dụng prediction đã lưu từ
ngưỡng 0.05. Đây là kiểm tra định tính, chưa có ground truth để tính AP. Cùng cạnh
dài và FP32 nhưng preprocessing của hai kiến trúc vẫn khác nhau. `paraglider` là
prompt bổ sung ngoài LVIS, giữ riêng `parachute` để kiểm tra nhầm nhãn. Không đổi
extractor production hay ghi object vào corpus/index.

Sau khi sửa worker hoặc cell nguồn, chạy `python scripts/build_object_compare.py`
từ backend để sinh lại notebook và đồng bộ worker vào dataset local nếu có.

## Quy ước dùng chung

Các notebook 00–11 dùng `scripts/notebook_runtime.py`: bootstrap → cấu hình Drive →
chuẩn bị input → xử lý → upload/verify. Cấu hình ID/range trong cell cấu hình có
ưu tiên; chạy cell setup không thay ID người dùng bằng giá trị catalog cũ.

```text
/kaggle/working/ers/<NN-task>/        # Colab 09: /content/ers/09-visual-index/
  event-retrieval-system/data/      # layout dữ liệu canonical cho backend
  batch_data/                      # notebook 03: cache input/output từng batch
  .venvs/<profile>/                 # runtime riêng ở các notebook khác; 03/04 không dùng
  logs/                            # log đầy đủ theo stage
  downloads/                       # ZIP/binary tải tạm
  models/                          # checkpoint và cache text prompt
  artifacts/                       # gói upload
```

Dùng `runtime.prepare_drive`, `download[_range]`, `upload[_files]` thay cho viết
lại bộ cài rclone và transport. Notebook 03 dùng `scripts/shot_notebook.py` để
đọc stats rclone và hiện progress dung lượng/tốc độ khi tải song song.
Upload kiểm tra bằng `rclone check` trước cleanup.
Các stage tùy nghiệp vụ vẫn giữ thứ tự riêng: 03 xử lý từng batch tải → embed →
upload/verify ZIP → upload/verify CSV vào Drive `map_shot` → dọn cache. Notebook 01 giữ bộ đóng gói bốn
folder canonical cùng phase barrier; không ghép map vào ZIP vector.

`ensure_env` ghi stamp sau khi cài và kiểm dependency thành công, tái sử dụng môi
trường hoàn chỉnh và nhận biết thay đổi requirements. Không tạo workspace ngẫu
nhiên mỗi lần chạy lại cell. Kernel chỉ điều phối; Paddle/Whisper chạy
bằng interpreter đã khai báo. Notebook 03 cài trực tiếp vào Python Kaggle, không tạo
venv; vLLM và worker dùng process mới của cùng Python. Ngoại lệ 00 chỉ dùng FFmpeg hệ thống; 01 giữ stack
CUDA/NVDEC của Kaggle để chạy PE/Omni, ghi rõ ở cell cài đặt. Notebook 08/09 và API
host dùng kernel CPU cho build/load, vLLM ở venv riêng. Notebook 04 cài trực tiếp
vào Python Kaggle, giữ Torch/Torchvision có sẵn và chạy Detic bằng process mới.

Notebook 04 đặt `MPLBACKEND=Agg` cho process Detic để không kế thừa backend
`matplotlib_inline` của kernel Kaggle. Nếu môi trường đã cài xong nhưng preflight
lỗi backend, đặt `ENV["MPLBACKEND"] = "Agg"` rồi chạy lại `scripts.setup_detic`;
không cần cài lại toàn bộ thư viện.

Cell tải input của notebook 04 dùng `DOWNLOAD_WORKERS=3`: tải và giải nén ZIP
keyframe song song trong batch, rồi mới tải map song song và validate từng video.
Mỗi phase có progress riêng, cập nhật khi một video hoàn tất.

Cell chuẩn bị model và extraction của notebook 04 in nối tiếp toàn bộ log ngay
trong output, giữ progress bar và file log đầy đủ; không giới hạn 16 dòng/panel.

Notebook 04 dùng `scripts/object_notebook.py`, mặc định `BATCH_SIZE=10` và
`GPU_IDS=None` để tự dùng tối đa hai GPU hiện có. Mỗi GPU có process Detic riêng,
chỉ nhìn thấy GPU được gán, giữ model xuyên suốt batch; worker rảnh nhận video
tiếp theo. `GPU_IDS=[0]` chạy một GPU. Không chia một ảnh lên hai GPU, không đổi
threshold/precision/schema. CLIP cache được chuẩn bị tuần tự lúc khởi động để hai
worker không cùng ghi cache. Progress/log có nhãn GPU; log đầy đủ ở
`WORK/logs/object-gpu-<id>.log`.

Mỗi batch tải keyframe, tải và kiểm tra map, rồi chạy extraction.
Sau đó tối đa `UPLOAD_WORKERS=5` worker đóng gói và upload ZIP song song.
Notebook 04 bỏ bước `rclone check` sau upload. Khi `CLEANUP_AFTER_UPLOAD=True`,
worker chỉ xóa cache và ZIP của video khi `rclone copyto` thành công.
Dữ liệu lỗi được giữ lại trong `WORK/batch_data_histogram`, tách khỏi cache K-Means cũ.
Weights, source, CLIP cache và log vẫn được giữ. Batch đã dọn
sẽ được tải và xử lý lại nếu chạy lại toàn bộ cell; chưa có skip theo receipt Drive.
Hai GPU có thể tăng throughput extraction; download/upload và CPU xử lý màu vẫn
giới hạn tốc độ tổng. Test CPU mô phỏng hai process, không thay cho đo trên Kaggle.

`BATCH_SIZE=10` là số video trong batch tải/upload; `INFERENCE_BATCH_SIZE=4`
là số frame trong một forward trên mỗi GPU. Adapter gọi trực tiếp model bên dưới
DefaultPredictor với danh sách input, giữ preprocessing và kích thước mask gốc.
Trong từng video, GPU detect hết các frame còn thiếu trước, theo microbatch 4;
sau đó CPU lọc mask trùng bằng IoU, tính histogram màu và ghi PNG/JSON.
Mỗi mask dùng tối đa 4.096 pixel trong vùng foreground, gán theo màu Lab gần nhất
trong 11 màu rồi chuẩn hóa tỷ lệ của tối đa 3 màu phổ biến nhất. Màu chính và
counts theo màu có thể khác bản K-Means. Mức nén PNG giữ nguyên. Không còn chờ CPU
writer giữa các microbatch. Raw box/score/class/mask được lưu tạm ở
`WORK/batch_data_histogram/object_spool/<DATASET>/<video>/`. Mask boolean được bit-pack
không mất dữ liệu (không nén PNG/tính màu ở pha GPU), giảm khoảng 8 lần phần mask
trên đĩa; chỉ giữ một microbatch raw trong RAM. Pha CPU đọc một frame mỗi lượt,
giải bit-pack, xử lý rồi xóa file tạm sau khi JSON/mask cuối đã được ghi thành công.
Các file tạm không nằm trong ZIP object đầu ra. Bước GPU vẫn cần chuyển kết quả
về CPU và ghi spool; tốc độ còn phụ thuộc I/O. Worker báo xong video sau cả hai pha,
GPU đó chờ trong pha CPU của video trước khi nhận video mới.
Log có `DETECT VIDEO START/COMPLETE`, `RAW SPOOL`, `CPU POSTPROCESS COMPLETE`,
`filter`, `colors+write`. Lỗi giữ input và raw spool chưa xử lý; lần chạy lại bỏ qua
frame có JSON/mask hợp lệ và detect lại các frame chưa hoàn tất, không tái dùng raw
spool cũ. OOM dừng và giữ cache để giảm `INFERENCE_BATCH_SIZE`; không tự giảm
ảnh/threshold hoặc bỏ mask. Chưa đo VRAM/tốc độ trên GPU Kaggle thật.

Notebook 11 cài DALI trong kernel API và bắt buộc mọi ảnh rerank/ảnh tham chiếu đi
qua DALI trên GPU 1. Pipeline khởi tạo khi nhận ảnh từ client, không yêu cầu
JPG nguồn trên server lúc startup; lỗi DALI giữ thứ tự candidate cũ. `RERANK_IMAGE_MAX_SIDE=1024` giới hạn cạnh dài,
giữ tỷ lệ và không phóng lớn ảnh nhỏ. vLLM reranker dùng 85% VRAM để chừa chỗ cho
DALI; embedding GPU 0 không đổi. `RERANK_BATCH_SIZE=4` giới hạn microbatch DALI
và `--max-num-seqs` của vLLM. Toàn bộ candidate được gửi trong một request `/score`,
không chia thành các request tuần tự. Ảnh tham chiếu và candidate được chuẩn bị chung,
khử trùng đường dẫn và xử lý GPU từng batch; không cắt bỏ ảnh. Không cần build lại bundle/index. Hiệu suất thực
tế cần kiểm tra trên hai T4 của Kaggle.

Worker xuất tiến trình để `notebook_progress.py` vẽ `tqdm.notebook`: tái sử dụng
bar theo slot, một panel log giới hạn chiều cao cho mỗi stage, giữ log đầy đủ trên
đĩa. Worker persistent 01 cũng dùng panel này, không xóa/tạo lại bar sau mỗi video.
Không chạy notebook extraction để kiểm thử trên máy CPU; kiểm tra logic bằng
artifact nhỏ và mock transport. 11 chỉ tải/verify/restore/load, không build index.

Tham khảo cách chia setup/input/execution của [Ultralytics notebooks](https://github.com/ultralytics/notebooks/blob/main/notebooks/how-to-count-the-objects-using-ultralytics-yolo.ipynb)
và [Hugging Face cookbook](https://github.com/huggingface/cookbook). Phần transport,
kiểm provenance và phase barrier được giữ theo contract của repo này.

## Thứ tự luồng chính

Số thứ tự giúp theo dõi pipeline; có thể bỏ qua bước đã có artifact hợp lệ trên Drive. Các bước 04, 05 và 06 độc lập sau khi có dữ liệu đầu vào. Chạy cùng dataset/range cho những artifact sẽ dùng chung ở bước 08.

| Bước | Notebook | Đầu vào → đầu ra |
| --- | --- | --- |
| 01 | [Trích keyframe và scene](01_extract_keyframe.ipynb) | Video → JPG, scenes và map keyframe |
| 02 | [Embedding keyframe Qwen](02_embed_keyframe.ipynb) | JPG → vector keyframe 1024 chiều |
| 03 | [Embedding shot Qwen](03_embed_shot.ipynb) | Video + scenes + map → vector shot và map_shot |
| 04 | [Object và mask Detic SwinB](04_extract_object.ipynb) | JPG + map → object JSON, mask, màu và counts |
| 05 | [OCR PaddleOCR](05_extract_ocr.ipynb) | JPG → OCR JSON |
| 06 | [ASR Faster-Whisper](06_extract_asr.ipynb) | Video → transcript JSON |
| 07 | [Embedding ASR Qwen](07_embed_asr.ipynb) | Transcript → vector ASR 1024 chiều |
| 08 | [Tải và build bộ backend](08_build_backend.ipynb) | Artifact tải song song; tải hết JPG trước build, tính màu rồi xóa → build index/ES → upload bundle không JPG/video |
| 11 | [Host hierarchical](11_host_hierarchical.ipynb) | Tải gói đã index → kiểm tra → restore/load → chạy API và hai query model; không build/seed |

Bước 03 giữ nguyên từng shot trong `scenes`: **8 frame theo thời gian trong toàn shot → 1 vector 1024 chiều**, không chia cửa sổ 12 giây. Shot dưới 8 frame lặp lại frame trong chính shot đó. Cài trực tiếp vào Python Kaggle và chạy theo **batch tối đa `BATCH_SIZE=10` video: tải → embed → upload/verify ZIP → upload/verify CSV vào `map_shot` → dọn cache local**. Chỉ tải batch tiếp theo sau khi batch hiện tại đã xong. `DOWNLOAD_WORKERS=3` tải song song video trong batch; `EMBED_WORKERS=2` giới hạn request đến model nạp một lần trên GPU 0. Có bar dung lượng/tốc độ từng file và tổng số file tải, progress decode/shot/upload; lúc nạp model có thời gian chờ và log trực tiếp. `CLEANUP_AFTER_UPLOAD=True` dọn video/scenes/map/vector/ZIP trong cache riêng sau khi verify cả ZIP và CSV; lỗi thì giữ batch. Tắt cleanup nếu cần giữ file local. Không xóa nguồn Drive. Notebook 08 lấy ZIP từ shot embedding root và CSV từ folder `map_shot`, lưu local ở `data/map_data/map_shot/<DATASET>/`. Vector cửa sổ cũ vẫn có thể được đóng gói với map_shot gốc; index ghi đúng profile thực tế. Muốn chuyển sang toàn shot thì chạy lại 03 và build lại 08; không sửa nhãn provenance để giả làm vector mới.

## Đối chiếu producer và host (rà ngày 06/12/2026)

Host 11 kiểm tra API Shot/plan và file skill runtime trước khi chạy ES/GPU, đồng
thời in commit đang dùng. Shot độc lập dùng index/map có sẵn; semantic search trong
video modal dùng API cũ với video_ids. Các thay đổi UI này không yêu cầu build lại
bundle. Cần đưa code/skill lên REPO_REF cấu hình trong notebook trước khi chạy
Kaggle; nếu kernel đã import code cũ thì restart kernel. Skill runtime là
`.agents/skills/hierarchical-video-search/SKILL.md`, không phải bản thiết kế
`video-moment-search`.

| Notebook | Nguồn và kiểm tra nối dữ liệu |
| --- | --- |
| 00 | Chỉ nén media LHE, không phải nguồn video V3C cho 03/06. |
| 01 | V3C tải từ `videos` trong catalog, upload về root V3C `1Who2mUUJOMii-oSCFa3THj911QHPWs7L`: `keyframes/`, `scenes/`, `embeddings/` PE PKL, `map_keyframes/`. PE PKL không phải Qwen NPY. Giao diện tải chỉ còn Drive. |
| 02 | JPG từ `keyframes` → ZIP Qwen NPY vào `keyframe_embeddings`; hai root tách biệt. |
| 03 | Video + scenes + map keyframe; không lấy ảnh keyframe thay cho 8 frame của shot. ZIP shot và CSV `map_shot` upload riêng. |
| 04 | JPG từ `keyframes` + CSV từ `map_keyframes`; kiểm tra bộ ID trước extraction và đối chiếu frame/timestamp khi dùng object cache. |
| 05 | JPG từ `keyframes` → OCR JSON; không đọc ZIP embedding làm ảnh. |
| 06 | Cùng video Drive với 01/03 → transcript JSON. |
| 07 | ASR JSON → NPY theo ordinal segment; video transcript rỗng vẫn có ZIP rỗng hợp lệ để host kiểm đủ range. |
| 08 | Resolve đúng catalog cho JPG, Qwen keyframe/shot/ASR, OCR, object/mask và folder riêng `map_shot`. Không tải video; JPG được tải hết trong range trước build, giữ đến khi tính màu 5×5 thành công rồi xóa. Tải file song song có bar byte/file, không rclone check/readback; chỉ giải nén ZIP trong range. Build `map_asr` ở bước chuẩn bị 08; host 11 chỉ đọc map đã build. |
| 09 → 10 | 09 lấy map và Qwen vector từ catalog, đóng map tại `data/map_data/map_keyframe/V3C/` để 10 đọc đúng cấu hình. Đây là nhánh visual riêng, không cung cấp đủ object/ASR/mask như 08. |

Các producer clone repo cập nhật nhánh bằng fast-forward khi dùng lại checkout. Notebook 09 vẫn giữ checkout người dùng và kiểm tra khả năng tương thích; cập nhật thủ công nếu checkout quá cũ. Kiểm thử CPU dùng archive và dịch vụ giả để kiểm tra nguồn/đường dẫn/thứ tự; không xác nhận quyền truy cập hoặc nội dung hiện tại của Drive, tốc độ hay inference GPU. Catalog hiện chỉ có nguồn V3C đã được chỉ định; không tự lấy nguồn V3C để thay cho LHE chưa cấu hình.

## Notebook tùy chọn và tham khảo

- [00 · Nén video NVENC](00_compress_video.ipynb): tùy chọn chuẩn bị media; không phải bước bắt buộc của retrieval.
- [09 · Đóng gói visual index V3C1 trên Colab](09_build_visual_index.ipynb) và [10 · Host visual backend](10_host_visual.ipynb): luồng visual riêng, không thay thế host hierarchical 11 của backend đầy đủ.
- [90 · Caption InternVL cũ](90_legacy_caption.ipynb): legacy, không thuộc luồng chính.

## Chi tiết từng notebook

Luồng chính hiện hành: keyframe → embedding ảnh; `03_embed_shot.ipynb` → shot trực tiếp; `04_extract_object.ipynb` → object JSON + mask + màu/counts; `06_extract_asr.ipynb` và `07_embed_asr.ipynb` → ASR; `08_build_backend.ipynb` → tải/build/đóng gói; `11_host_hierarchical.ipynb` → tải bộ đã index và host. Hai notebook mới có dataset/range inclusive, rclone và ZIP từng video tương tự notebook cũ. Cấu hình nguồn chung ở `configs/drive_sources.json`; map nằm trong `map_data/{map_keyframe,map_shot,map_asr}`. Xem [pipeline](../docs/PIPELINE_GUIDE.md) trước khi chạy.

`90_legacy_caption.ipynb`, phần caption của notebook embed cũ và thử nghiệm speed là legacy; không chạy trong pipeline chính. SAM3 cũ đã gỡ. Production dùng Detic SwinB LVIS+COCO+ImageNet-21K, confidence 0.355; mapping LVIS ở `configs/vocabularies/lvis_mapping.csv`.


- `09_build_visual_index.ipynb`: Colab CPU, ID 00001–07475, chỉ map + Qwen/vLLM embedding. Chuẩn bị repo cập nhật tại `/content/event-retrieval-system`, config rclone tại `/content/rclone.conf`. Năm bước: tải → kiểm kê/validate/giải nén đúng cây data → build FAISS/metadata relative/cache FP32 → reload và test 10 query có warm-up, thời gian từng query/mean/min/max → đóng `event-retrieval-system.zip` chứa trực tiếp `data/`. Mặc định dừng nếu thiếu/hỏng, chỉ cho thiếu khi bật rõ `SKIP_MISSING_VIDEOS`. ZIP chứa toàn bộ data hiện có, gồm các range cũ; giải nén vào gốc repo đích. Không cần token Kaggle, không publish public. Cache tải ở ngoài repo/data; cần đủ chỗ cho data, index/cache và ZIP cuối. Các file `package_v3c1_*_cell.py` là cell rời của luồng cũ, không dùng để thay cell của notebook năm bước này.

- `01_extract_keyframe.ipynb`: từng video Drive → OmniShotCut mọi khoảng coi là general → timestamp 3 FPS / vùng tối đa 30 giây → GPU quality + PE-Core-L14-336 → P3 common/medoid/unique + MMR budget=None → dedup cosine >0,96 chỉ giữa shot kề nhau → JPG → scene cuối → ZIP/upload/cleanup.
- `00_compress_video.ipynb`: tải từng video từ Drive nguồn, NVDEC → CUDA resize → HEVC NVENC 480p, upload vào `videos/` của Drive đích. Cell cuối in tiến độ rclone và FFmpeg.
- `02_embed_keyframe.ipynb`: chọn `DATASET=V3C` hoặc `DATASET=LHE`, trích xuất Qwen3-VL-Embedding-2B qua vLLM từ ZIP keyframe và upload ZIP vector.
- `05_extract_ocr.ipynb`: tải ZIP keyframe theo dải video ID từ Drive, clone nhánh `vbs-dev`, cài PP-OCRv6 trong venv riêng để tránh xung đột NCCL với Torch GPU của Kaggle, dùng model chọn trong `configs/ocr_extraction.yaml`, rồi upload JSON OCR thô theo lô 10 video.
- `06_extract_asr.ipynb`: tải video V3C theo dải ID từ Drive, chạy Faster-Whisper large-v3 INT8 với Python có sẵn của Kaggle và PyAV <19, rồi upload chỉ JSON ASR theo lô 10 video; model và video đã tải được dùng lại khi chạy tiếp trong cùng phiên.
- `90_legacy_caption.ipynb`: tải video V3C cùng Drive nguồn của ASR, clone nhánh `vbs-dev`, tách general shot bằng OmniShotCut rồi caption theo batch bằng InternVL3.5-2B qua vLLM. Prompt nằm trong một cell riêng để thử nghiệm mà không cần sửa repo trên GitHub. Shot lưu `scenes/V3C/<id>.scenes.txt` (frame đầu/cuối inclusive); caption lưu theo model và prompt trong `captions_2b/<run_id>/V3C/<id>.json` gồm `video_id`, `start`, `end`, `caption`. Upload chỉ caption JSON lên Drive đích theo lô tối đa 10 video; checkpoint `.partial.json` cho phép tiếp tục video dở dang. Không tạo venv.
- `07_embed_asr.ipynb`: chọn `DATASET`, `START_VIDEO_ID`, `END_VIDEO_ID` theo cùng quy ước với `02_embed_keyframe.ipynb` (V3C 5 chữ số, LHE `LHE` + 2 chữ số; range gồm hai đầu); chỉ tải, embed và upload đúng các video trong range. ASR mặc định chỉ cần transcript JSON; mapping được dựng tại bước chuẩn bị 08. Mỗi segment có text lưu vector riêng theo ordinal JSON tại `asr/<DATASET>/<video_id>/<segment_number>.npy` và/hoặc `caption/<DATASET>/<video_id>/<segment_number>.npy`. Caption là tùy chọn legacy. ASR được phép thiếu một phần embedding: chỉ segment có vector được index, preparation/host báo rõ coverage.
- `08_build_backend.ipynb`: CPU preparation. Tải ảnh, video playback, scenes, keyframe/shot/ASR NPY, map keyframe/shot, ASR/OCR JSON, object/mask đúng range. Build visual/shot/ASR FAISS và FP32 caches, map_shot/map_asr, màu 5×5, OCR/object Elasticsearch 8.18.0. Xuất snapshot ES, dừng ES, đóng gói `data/` với manifest SHA-256 từng file và upload vào `V3C root/backend/hierarchical-backend.zip`. Không khởi động model GPU, Codex hay API.
- `11_host_hierarchical.ipynb`: chỉ tải một gói đã chuẩn bị, kiểm checksum/FAISS/cache/map, restore index ES từ snapshot rồi load và chạy API. Không gọi builder FAISS, không tính lại màu/map, không seed OCR/object, không embed corpus. GPU 0 query embedding, GPU 1 reranker. Codex CLI/login nằm ở host này để dùng agent Reasoning. Thiếu/stale/corrupt artifact thì báo lỗi và yêu cầu chạy lại 08; không tự sửa bằng cách rebuild.

Chạy caption extraction trực tiếp trong repo: từ `backend/`, dùng `python -m scripts.caption.extract.run --dataset v3c` (hoặc `lhe`). Mặc định đọc `../data/videos/<DATASET>`, dùng/tạo shot tại `../data/scenes/<DATASET>`, và ghi JSON tại `../data/captions/<DATASET>`. CLI hỗ trợ `--video-id`, `--input-dir`, `--scenes-dir`, `--output-dir`, `--overwrite`. Đây là pipeline legacy; host mới không chạy caption extraction.

Caption speed labels: sau shot detection, SpeedPredictor gắn nhãn toàn bộ caption segment trong RAM trước khi nạp InternVL3.5/vLLM. Giữ nguyên 16 frame theo checkpoint, nhịp tham chiếu 7.5 FPS, 3 lượt dự đoán thích nghi (window count, neo cửa sổ cuối, lấy đều frame, tổng hợp log-score, giới hạn factor theo thời lượng và FPS thực) theo code tác giả; không nội suy vị trí, không dùng 40 frame/5 giây. NVDEC và chuẩn hóa/resize/inference trên CUDA, không fallback CPU. Chỉ giữ một segment đã resize trong GPU khi dự đoán. Shot dưới 2.133s hoặc không tạo được cửa sổ hợp lệ báo unknown, không thêm từ chỉ tốc độ. Ngưỡng >1.8 timelapse, <0.6 slow-motion. Console mặc định hiển thị progress bar OMNI/SPEED/CAPTION; bật VERBOSE_LOGS để xem log chi tiết hoặc PRINT_CAPTIONS để xem caption cuối; không tạo file log hay file score/label. Notebook dùng subprocess -u, PYTHONUNBUFFERED và flush từng dòng. JSON cuối giữ bốn trường cũ, partial JSON phục vụ resume. Run ID gồm cấu hình nội dung caption để không dùng nhầm kết quả 40-frame cũ. Cần kiểm định lại ngưỡng trên luồng suy luận gốc; không phải xác nhận giám định video đã chỉnh tốc độ.

## VLM keyframes trên Kaggle T4

`01_extract_keyframe.ipynb` là notebook duy nhất cho bản VLM mới hợp nhất V3C.
Luồng canonical: OmniShotCut mọi khoảng coi là general → lấy mẫu theo PTS 3 FPS → GPU quality
+ PE-Core-L14-336 → P3 common/medoid/unique, MMR budget=None → dedup cosine
>0.96 chỉ giữa shot kề nhau → CUDA JPEG → scene/map → ZIP/upload/cleanup.
Giữ clean shot gốc, vùng sampling tối đa 30 giây; không gộp shot ngắn và không
dedup trong cùng shot. Shot toàn mẫu đồng màu bị bỏ, shot còn tín hiệu có
fallback nonflat. Không còn notebook thử nghiệm V3C hoặc đường clustering cũ.

### Chạy notebook

1. Config: chọn `DATASET="V3C"` hoặc `LHE`; cả hai dùng `START_VIDEO_ID`,
   `END_VIDEO_ID` (gồm hai đầu). Mặc định V3C 02017–02095; V3C cho phép 1..28450,
   tự xác định V3C1/V3C2/V3C3 kể cả range qua ranh giới collection. LHE cho phép
   1..75. Đổi range thì chạy lại cell config và cell rclone để tạo lại `jobs`,
   sau đó mới chạy cell xử lý. Pipeline ID `vlm-p3-quality-v2`.
2. Cài trực tiếp vào Python Kaggle, dùng scientific/PyTorch stack sẵn có.
3. Rclone: mặc định `DOWNLOAD_SOURCE='gdrive'`. V3C tải từ Drive nguồn
   `1eNWS3BY-C2vrAk6ADDC1Illc-ots88Il`, hỗ trợ file `<ID>.<extension>` ở root
   hoặc thư mục con. Cả Drive và SFTP đều dùng `START_VIDEO_ID`, `END_VIDEO_ID`;
   thiếu video, file rỗng hoặc có nhiều bản cùng mức ưu tiên sẽ báo lỗi trước khi tải.
   Notebook hiện chỉ dùng Google Drive; không có nhánh SFTP. Thiếu file, file rỗng
   hoặc trùng bản cùng mức ưu tiên bị chặn trước khi tải. LHE dùng tên `LHE##.mp4`.
   Dùng file rclone.conf riêng tư hoặc Kaggle Secret `RCLONE_CONFIG`.
4. Giải nén source canonical nhúng sẵn, kiểm tra imports/CUDA. Bootstrap clone/update đúng branch; source nhúng được kiểm tra đồng bộ với repo.
5. Chạy batch: `VIDEO_BATCH_SIZE=1`, `UPLOAD_WORKERS=4` mặc định.
   Tải đủ batch → extract tuần tự trong một persistent worker → package cả batch →
   upload song song trong từng folder, chờ xong lần lượt keyframes → scenes →
   embeddings → map_keyframes → cleanup. Không thêm tầng V3C/LHE trên Drive.
   `UPLOAD_DONE` chỉ cập nhật sau upload đủ bốn folder và cleanup thành công.
   Lỗi giữ workspace `jobs/<V3C|LHE>/<id>` để chạy lại; chưa tải batch tiếp.

### Model, timeline và input

OmniShotCut v1.5 pin revision, cùng overlap/padding/stitching upstream;
Mọi khoảng detect được coi là general cho trích keyframe; không lọc theo intra label dự đoán. Omni và PE-Core load lazy một lần, cùng giữ
trên GPU 0 qua các video và batch, inference tuần tự. Worker đóng khi xong/lỗi/interrupt.
NVDEC decode/RGB, resize/normalize, quality, embedding và nvJPEG chạy GPU;
P3/k-medoids/AUCC, demux/điều phối, ZIP STORE và ghi byte ảnh dùng CPU.
Decode batch 8, embedding batch 16, tối đa hai tác vụ ghi ảnh; không cache toàn bộ RGB.
Hai T4 không tự gộp VRAM. Chưa benchmark tốc độ/VRAM hay chạy end-to-end GPU local.

Quality: RGB histogram 8×8×8 (>5 bin); ảnh rộng tối đa 320, Laplacian >=20,
brightness 10..245, loại khi entropy <1.2 đồng thời edge density <.002.
Canny PyTorch GPU 80/160; điểm .35 sharpness + .25 exposure + .20 entropy + .20 edge.
Resize/color conversion có thể lệch OpenCV/PIL, không bảo đảm kết quả bitwise.
Dedup ưu tiên quality rồi frame sớm, chỉ so với ảnh đã giữ; không gộp bắc cầu.

Timeline dùng ffprobe packet PTS/flags, không decode CPU để kiểm tra.
Loại packet discard; bỏ packet cuối của AVC MP4/MOV khi byte NAL xác nhận
end-of-sequence/stream. Duplicate khác và mismatch frame vẫn báo lỗi.
SimpleDecoder giới hạn batch cuối theo display total; ThreadedDecoder kiểm tra EOF.
Raw shot cache ở `.cache/omni_general_shot_timeline_v1/`; scene inclusive chỉ được
publish sau export và chỉ giữ shot có keyframe cuối, map publish sau cùng.

Codec/profile không hỗ trợ T4 NVDEC (DNxHD/ProRes, H.264 10-bit/4:4:4,
HEVC 4:2:2...) chuyển tạm trong `jobs/.../transcoded/`: FFmpeg CPU decode →
h264_nvenc, p1/CQ18/yuv420p, không ép FPS/resize. Kiểm tra frame count/PTS tương đối
(tolerance 2 microseconds), rồi smoke test NVDEC/JPEG trước model. OOM, mismatch
và error 300 chung chung không kích hoạt chuyển mã. Bản gốc giữ nguyên;
manifest cho retry, cleanup sau upload thành công. Cần FFmpeg có h264_nvenc.
Chuyển màu/nén có thể ảnh hưởng pixel và lựa chọn keyframe.

### Mã nguồn và kiểm tra

- `src/keyframe_extraction/`: thuật toán P3, quality, export, model cache,
  worker protocol, input codec và remote jobs.
- `scripts/keyframe_extraction/vlm_worker.py`: worker GPU canonical.
- `scripts/keyframe_extraction/vlm_run_cell.py`: cell xử lý notebook.
- `scripts/keyframe_extraction/build_vlm_keyframes.py`: đóng gói trực tiếp từ
  source repo theo manifest; không lấy source từ ZIP cũ, không giữ code merge/migration.

Sau sửa source, từ backend chạy:

```bash
python scripts/keyframe_extraction/build_vlm_keyframes.py
python -m unittest tests.test_vlm_keyframes tests.test_vlm_remote_jobs tests.test_video_io -q
```

Chạy lại cell code 4 rồi 5 để dùng bundle mới. Ba suite kiểm tra P3/quality,
source notebook, resident worker, thứ tự upload/cleanup, packet timeline và codec
fallback. Kiểm tra CPU/mock không thay thế chạy pipeline thật trên Kaggle T4.

## Caption InternVL3.5 + vLLM

Notebook `90_legacy_caption.ipynb` dùng duy nhất `OpenGVLab/InternVL3_5-2B` qua vLLM; đã bỏ backend Transformers tuần tự và notebook thử nghiệm model cũ. Chạy lại cell 2 → 3 → 4 → 5 khi nâng cấp. Sửa prompt/batch/FPS ở cell 3 rồi chạy lại cell 5 trong cùng phiên.

Cell 2 cài `backend/requirements-caption.txt`, pin vLLM 0.11.2 và Transformers 4.57.1; vLLM yêu cầu bộ Torch 2.9.0/torchvision 0.24.0 tương ứng. Vì vậy bộ Torch có sẵn trên Kaggle có thể bị thay thế. Không cài chồng `backend/requirements.txt` vào runtime caption. Notebook kiểm tra imports/CUDA trong process mới và không import Torch/vLLM vào kernel. Dùng runtime Linux có NVIDIA GPU/driver tương thích; chưa chạy end-to-end trên GPU máy phát triển.

Mặc định lấy mẫu đều **1.5 FPS, tối đa 16 frame/shot**, theo FPS thực. Mỗi frame là một tile theo config model (448×448), đánh số và có timestamp. Dùng đầu vào multi-image theo thứ tự frame, tương ứng cách video chat của model; vLLM xử lý image tokens/normalization. Một tile/frame, không thinking, không quantization. BF16 trên GPU hỗ trợ, FP16 trên T4. Giữ nguyên prompt người dùng và giới hạn 220 output tokens; nếu caption bị giới hạn độ dài sẽ có WARNING để tăng `MAX_NEW_TOKENS`.

Tự nhận GPU visible ở runtime: **1 GPU → TP=1, tối đa 3 shot đồng thời, 6 shot/batch; 2 GPU → TP=2, tối đa 6 shot đồng thời, 12 shot/batch**. Nếu thấy hơn hai GPU thì chỉ dùng hai GPU đầu. TP=2 chia model qua cả hai GPU, không phải hai engine độc lập. GPU memory utilization áp dụng cho từng GPU; số shot đồng thời là giới hạn toàn engine, không nhân thêm lần nữa. SpeedPredictor/OmniShotCut vẫn dùng GPU 0 theo thứ tự trước khi nạp vLLM. Notebook in tên/VRAM thực tế và kế hoạch trước inference, CLI tự xác nhận lại GPU count. Chưa benchmark một/hai GPU Kaggle, không khẳng định TP nhanh gấp đôi vì còn giao tiếp giữa GPU. Một thread lấy frame/resize cho batch kế tiếp trong lúc GPU sinh caption, chỉ giữ tối đa một batch chờ. Reader không bị dùng đồng thời bởi nhiều thread; tokenizer chuẩn bị prompt tách riêng tokenizer của engine. Chỉ giữ ảnh đã resize trong hàng đợi để giảm RAM/IPC. Engine được dùng lại cho toàn bộ lô video; không gc/empty_cache sau mỗi shot. Bật chunked prefill, prefix caching và CUDA graph/compilation. Cache tiền xử lý ảnh tắt vì hầu hết frame chỉ được dùng một lần. Không tự giảm frame hoặc retry engine sau CUDA OOM.

Các biến tại cell 3:

| Biến | Mặc định | Ý nghĩa |
| --- | --- | --- |
| `CAPTION_BATCH_SIZE` | auto | 6/12 shot mỗi lần cho 1/2 GPU; có thể đặt số nguyên |
| `TENSOR_PARALLEL_SIZE` | auto | 1 GPU dùng TP=1, ≥2 GPU dùng TP=2 |
| `MAX_NUM_SEQS` | auto | 3/6 shot đồng thời cho TP=1/2 |
| `GPU_MEMORY_UTILIZATION` | 0.88 | Ngân sách GPU của vLLM |
| `MAX_MODEL_LEN` | 6144 | Context gồm image/text/output tokens |
| `MAX_NUM_BATCHED_TOKENS` | auto | 4096/8192 cho TP=1/2; giảm khi thiếu VRAM |
| `PRINT_CAPTIONS` | False | True để in từng caption cuối |
| `VERBOSE_LOGS` | False | True để bật log INFO chi tiết thay cho bar |
| `ENFORCE_EAGER` | False | True tắt graph/compile khi thiếu VRAM |
| `MAX_FRAMES` | 16 | Giảm 12/8 nếu muốn thử đánh đổi chất lượng/VRAM |
| `MIN_COLOR_BINS` | 5 | Loại frame khi số bin màu có pixel **<5**; đúng 5 bin vẫn giữ |

OOM trong engine: đọc traceback, giảm concurrency/token budget hoặc bật eager và chạy lại CLI (cell 3 + 5). OOM khi khởi động: có thể cần giảm GPU memory utilization để chừa chỗ graph/vision encoder; tăng tỷ lệ chỉ khi log báo thiếu KV-cache và GPU còn đủ chỗ. Không có cam kết nhanh gấp bao nhiêu khi chưa benchmark. Lần đầu compile/load lâu hơn các batch sau.

Mặc định chỉ hiện progress bar cho load model, OMNI decode/windows, SPEED và CAPTION; warning/error/traceback luôn giữ lại. Decode upstream không cung cấp số frame theo thời gian nên bar OMNI decode là 0/1 video, không bịa phần trăm frame. Model loading gồm download/compile/capture, dùng bar 0/1 model để theo dõi thời gian chờ. Event tiến độ được worker stream qua stdout, notebook dựng một bar cho từng stage/video, throttle .5s; không in bar mới cho mỗi event. Chạy CLI trực tiếp dùng tqdm terminal. Chỉ chế độ verbose mới bật diagnostics NVDEC và log từng frame/pass/score. `PRINT_CAPTIONS=True` in caption cuối từng shot. Không ghi file log.

CAPTION bar tính số cửa sổ đã xử lý (gồm shot skipped), có postfix tổng inferred/skipped và tốc độ batch. Batch đã checkpoint mới tăng bar; lỗi không tự đẩy bar lên 100%. Checkpoint sau mỗi batch thành công; lỗi giữa batch thì chỉ batch đó phải chạy lại. Số frame/thứ tự/nhãn/schema không đổi khi tắt log. Đặt `CAPTION_VERBOSE=1` cho CLI để debug; `CAPTION_PROGRESS_PROTOCOL=1` dành cho notebook pipe.

SpeedPredictor, prefix timelapse/slow-motion và JSON bốn trường giữ nguyên. Thời gian nội bộ giữ độ chính xác của biên frame, không làm tròn 3 chữ số trước khi sample để tránh lấy nhầm frame shot kế. Run ID gồm model/prompt/frame/nhãn tốc độ và backend để tách kết quả local. Chỉnh batch/VRAM không đổi run ID hoặc checkpoint signature, nên có thể giảm concurrency và resume sau OOM; đổi frame/prompt sẽ tạo run mới. **Dùng folder Drive đích riêng để so sánh cùng video**; mặc định JSON cùng ID đã tồn tại vẫn bị bỏ qua. Không tự ghi đè kết quả trên Drive.

Frame caption được lọc trước resize bằng histogram **RGB 8×8×8, [0,256)** trên toàn frame, cùng cách chia bin của quality gate keyframe; gồm cả giá trị kênh 255. Chỉ áp dụng tiêu chí màu này, không thêm lọc độ nét/sáng/tương phản. Ngưỡng caption theo yêu cầu là **<5 thì loại, ≥5 giữ**, khác điều kiện `>5` ở gate keyframe. Không resize trước khi đếm vì nội suy có thể tạo thêm màu. Giữ nguyên tập mẫu 1.5 FPS, không lấy bù hoặc lặp frame; timestamp các frame còn lại vẫn là thời gian gốc.

Khi VERBOSE_LOGS=True, `CAPTION-FILTER` in frame index/timestamp/bin count cho frame bị loại và tổng sampled/kept/dropped; mặc định các dòng này ẩn. Shot bị loại hết frame mẫu không gọi generate và không xuất segment; toàn video bị loại thì JSON là `[]` hợp lệ. Checkpoint nội bộ vẫn đánh dấu cửa sổ skipped để resume đúng vị trí và không lệch nhãn speed ở shot sau; JSON cuối chỉ có bốn trường cũ. Run ID và checkpoint signature chứa version/ngưỡng filter để tách khỏi kết quả trước khi lọc.

## Visual backend dùng ZIP đã build

[`10_host_visual.ipynb`](10_host_visual.ipynb) tải duy nhất
`backend/event-retrieval-system.zip` từ root Drive cấu hình ở cell đầu.
Mặc định remote `iamtro:`, root ID `1Who2mUUJOMii-oSCFa3THj911QHPWs7L`.
Notebook chọn đúng file bằng ID; thiếu hoặc trùng tên thì báo lỗi.

Chạy tuần tự:

1. Cell cấu hình: chọn `DATASET='v3c'`, đường dẫn `RCLONE_CONFIG_SOURCE`
   tới config Input; hoặc tạo Kaggle Secret `RCLONE_CONFIG` chứa nội dung config.
   `LOCAL_ARCHIVE` tùy chọn dùng ZIP đã attach, bỏ qua tải Drive.
2. Lấy source nhánh `vbs-dev`, cài dependencies. Bật Internet và GPU Kaggle.
3. Tải một ZIP vào `/kaggle/tmp/ers-downloads/`; kiểm tra kích thước,
   MD5 từ Drive nếu có và SHA256. Có thể điền `EXPECTED_ZIP_SHA256` từ Colab.
4. Giải nén các mục `data/...` vào `/kaggle/tmp/event-retrieval-system/data/`.
   Giữ nguyên FAISS, metadata relative và `vectors_fp32.npy`; không build,
   chuyển chiều hoặc encode lại dữ liệu. Kiểm tra CRC khi giải nén.
5. Kiểm tra index/cache 1024, số dòng metadata, đường dẫn relative, map video,
   đối chiếu vector cache/FAISS và self-query tối đa 10 mẫu. Sau đó khởi động
   Qwen vLLM và API, chạy query text thật có đo thời gian trước khi mở ngrok.

ZIP đúng checksum được dùng lại. Giải nén bị gián đoạn có thể chạy tiếp:
file cùng kích thước được đối chiếu CRC rồi mới bỏ qua. Bộ ZIP khác không
được tự trộn vào data có sẵn; dùng repo Working mới nếu đổi snapshot.
Trạng thái, credentials và runtime config nằm ngoài data/; notebook không
sửa CSV metadata hoặc file config trong repo. Runtime dùng cache FP32 memmap,
tắt NPY fallback. Thuật toán search của backend giữ nguyên.

Toàn bộ repo, data, ZIP, trạng thái và venv vLLM nằm dưới `/kaggle/tmp/`,
không lưu làm notebook output khi kết thúc session. Scratch cần đủ ZIP + dữ
liệu giải nén + packages/model. Có kiểm tra disk và
`DISK_RESERVE_GIB` mặc định 8 GiB; đây chỉ là dự phòng, không bảo đảm đủ mọi
runtime. Attach ZIP làm Kaggle Input giúp tiết kiệm một bản ZIP trong scratch.
Giải nén vẫn tạo nhiều file local; tránh được tải từng file nhỏ qua mạng.

UI dùng Semantic, tắt Reasoning. ZIP có ảnh/video thì dùng media local đúng
cây data/; ZIP chỉ có embedding/map/index thì cần media host riêng để hiển thị.
Kaggle Secret `NGROK_AUTHTOKEN` tùy chọn để mở URL API. Dừng cell host để đóng
API và tiến trình vLLM do cell khởi động. Kiểm thử local helpers bằng
`python -m unittest tests.test_visual_archive_notebook -v`; không thay cho
chạy Drive/GPU thật trên Kaggle.


Notebook 04 cài `requirements-objects.txt` trực tiếp vào Python Kaggle, không tạo venv hay cài thêm bộ Torch/CUDA. Detectron2 được build với Torch/Torchvision hiện có; constraints giữ nguyên hai phiên bản này khi cài dependency. Workspace `/kaggle/working/ers/04-objects-detic` chứa source, model, data và log. Worker chuẩn bị weights/vocabulary lúc khởi động, rồi giữ model trên mỗi GPU; từng batch tải → extraction → upload/verify → cleanup trước khi tải batch tiếp theo. Log nạp model, cache class, inference từng ảnh, màu/mask, cached/created và thời gian được stream ngay, đồng thời lưu ở `WORK/logs/`. SAM output cũ không được tự resume; cần regenerate object ZIP rồi seed lại Elasticsearch ở 08. Root Drive `objects` và contract JSON/mask không đổi. `IMAGE_SIZE`, `MAX_DETECTIONS`, `CONFIDENCE` nằm trong cell config; chạm max detections sẽ có warning counts có thể bị cắt.

### Gói hierarchical có sẵn index

`hierarchical-backend.zip` chứa trực tiếp `data/`: ảnh/video/scenes, raw embeddings, ASR/OCR/object JSON và masks, `map_data/{map_keyframe,map_shot,map_asr}`, visual/shot/ASR FAISS + metadata + `vectors_fp32.npy`, `database/color_5x5_<dataset>.npz`, `elasticsearch_snapshot/` và `backend_bundle.json`. Model weights/runtime, source code, token/rclone config và thư mục live ES không nằm trong gói. Host có thể tải query-model weights khi nạp lần đầu; đó không phải sinh lại embedding corpus/index.

Snapshot ES được restore bằng API của cùng version 8.18.0, không đọc JSON để index lại. Dữ liệu Lucene đã build được nạp vào ES runtime riêng theo bundle ID; nếu runtime chứa index của bộ khác thì dừng, không xóa để thay tự động. ASR runtime dùng FAISS, không cần một index Elasticsearch ASR riêng. Tất cả JSON/map/vector phải phủ đủ range; range chỉ có ASR rỗng cần bỏ `asr` khỏi source profile trước khi chuẩn bị, không giả tạo index ASR.

Chuẩn bị full bundle có video nên cần dung lượng cho data local và ZIP cùng lúc. Bắt đầu range nhỏ để xác nhận bộ producer đã đủ. Không có bước download/build nào trong notebook host ngoài tải bộ đã đóng gói và cài/nạp runtime.

## Progress và quản lý file thống nhất

Notebook dùng `tqdm.notebook`. Nhánh object, shot và ASR embedding stream event JSON theo từng dòng từ process con vào widget cố định; mỗi slot được reset/reuse thay vì tạo bar mới sau mỗi ảnh. Log hiển thị trong một panel cao cố định, giữ 16 dòng mới nhất; file log vẫn lưu đầy đủ. Không render escape cursor của tqdm terminal vào notebook. CLI thông thường vẫn dùng tqdm terminal.

Object JSON mới chỉ giữ `counts` dương và các instance thực sự được giữ lại trong `objects`; `processed_labels` giữ danh sách tên class đã xét để phân biệt zero detection với class chưa xử lý. Không lưu 618 record count rỗng nữa. Reader vẫn đọc được JSON cũ; khi resume nhánh object sẽ chuyển cached JSON cũ sang dạng gọn, không chạy lại model. Elasticsearch giữ đúng `processed_labels` để filter zero không bị sai.

Drive đã rà metadata bằng rclone remote `iamtro`: `map_shot` ID `1s89-1CM4zp7ESqg_eFx5gS-TmVFWNTPT` (đổi tên từ map_shots, giữ ID), `map_asr` ID `18sW-SGtGoZ6cwALmnM6moQ2NJlViD2ql`, ASR embedding ID `1_crWV225c0NOpV97V-8vmmyOcrWBAiej`, backend bundle ID `1Q9YOVwnD8zxHCnWq0sPtqLb6C0_SSOC8`. Các ID được lưu trong `configs/drive_sources.json`. Map ASR phụ thuộc alignment shot/keyframe nên được build tại 08, upload/verify CSV vào map_asr riêng sau ZIP bundle; đồng thời nằm ở `data/map_data/map_asr/<DATASET>/` trong bundle. Host 11 vẫn chỉ tải bundle có sẵn, không dựng/tải từng map để rebuild.

Folder mới không đồng nghĩa artifact đã sinh xong: cần chạy 07 để có ASR vector trước 08. Rà này chỉ đọc metadata folder/file, không chạy lại extraction/index hay benchmark.

## Agent pipeline và context scoring

08 kiểm tra coverage shot cho từng frame và ghi runtime policy; 11 load code/skill pipeline mới, không dựng index. Top-down context -> frame; bottom-up frame + context cố định. Các điểm embedding clip [0,1]; nguồn đã chọn nhưng thiếu = .1, nhiều segment dùng softmax-weighted mean riêng nguồn (T mặc định .1). Không cần re-embed chỉ vì đổi scoring. Các pool/steps là runtime state, không nằm trong artifact ZIP nguồn. 06 ASR giữ nguyên source/output root từ cell cấu hình, không ghi đè bằng catalog.


### Runtime object Detic

Notebook 04 giữ nguyên tải → chuẩn bị → extraction → đóng gói/upload/verify và
Drive root object. Runtime riêng Python 3.12 + Torch 2.7.1/cu126 được giữ như trước;
`requirements-objects.txt` không còn Ultralytics. `scripts.setup_detic` clone nguồn
Detic/Detectron2 theo commit pin, build Detectron2 bằng Torch hiện tại và preflight
GPU. Build chỉ được tái sử dụng sau khi stamp/preflight thành công. Cell config
đặt `CONFIDENCE=0.355`; checkpoint là bản LVIS+COCO+ImageNet-21K, không phải bản LI cũ.
Cache CLIP được sinh một lần và dùng lại ở cell extraction. Đổi detector cần
workspace mới, không tự xóa kết quả local cũ hoặc sửa nhãn provenance. Muốn deploy
artifact mới phải chạy lại 04 và chuẩn bị bundle/index object ở 08; host vẫn chỉ load.
