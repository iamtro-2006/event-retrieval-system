# Chuẩn bị dữ liệu và index cho V3C/LHE

Hai dataset vật lý của API là `v3c` và `lhe`. CAM là tên nhánh cũ, không dùng trong cấu hình runtime. Mỗi dataset chỉ bật một model semantic: `Qwen/Qwen3-VL-Embedding-2B`, engine `vllm`. PE-Core trong notebook VLM dùng để **chọn keyframe**, không phải embedding cho FAISS retrieval.

## Thứ tự chuẩn bị hiện hành

Video đầu vào cho shot embedding và ASR dùng cùng nguồn Google Drive với notebook keyframe: `1eNWS3BY-C2vrAk6ADDC1Illc-ots88Il` (key `videos` trong catalog). Folder `videos_output` dưới root đóng gói là vị trí media đầu ra riêng, không dùng làm nguồn video trích xuất. Notebook 03 và 06 chỉ lấy Drive, không có nhánh SFTP.

1. Dùng ảnh keyframe và map đã có; `02_embed_keyframe.ipynb` tạo Qwen keyframe embeddings khi cần. Nguồn JPG không phải nguồn NPY.
2. `03_embed_shot.ipynb`: tải video gốc + scenes có sẵn + map keyframe theo range inclusive; kiểm tra frame_idx/timestamp của video khớp map_keyframe, lấy 8 frame theo thứ tự trong toàn bộ shot gốc, không chia cửa sổ, gửi một input Qwen. Ghi vector 1024 và map_shot CSV; không dùng caption/speed. Cài trực tiếp vào Python Kaggle, không tạo venv. Xử lý theo `BATCH_SIZE=10`: tải batch → embed → upload/verify ZIP → upload/verify CSV vào folder Drive riêng `map_shot` → dọn cache rồi mới tải batch tiếp theo. `CLEANUP_AFTER_UPLOAD=True` chỉ dọn bản local sau khi xác minh cả ZIP và CSV; nếu lỗi thì giữ batch. Nguồn Drive được giữ nguyên. Có progress dung lượng/tốc độ từng file tải và tổng số file trong batch.
3. `04_extract_object.ipynb`: mặc định batch 10 video theo vòng tải keyframe song song → tải map/validate → extraction → upload/verify → cleanup local, rồi mới tải batch tiếp theo. Tự dùng tối đa hai GPU bằng hai worker độc lập giữ model xuyên suốt các batch; worker rảnh nhận video kế tiếp, log/progress có nhãn GPU. `INFERENCE_BATCH_SIZE=4` gom 4 frame trong một forward trên mỗi GPU, độc lập với batch video; trong mỗi video, detect hết frame trước rồi CPU mới lọc mask/lấy màu/ghi PNG-JSON. Raw output được lưu tạm dưới WORK/batch_data/object_spool bằng bit-pack mask lossless; chỉ giữ một microbatch raw trong RAM và xóa từng file tạm sau khi xuất frame thành công. GPU vẫn cần chuyển kết quả về CPU và ghi file tạm; worker chỉ nhận video mới sau cả hai pha. Worker báo xong video sau khi CPU writer hoàn tất; OOM dừng và giữ cache để giảm batch size chạy lại. `GPU_IDS=[0]` giới hạn một GPU; `CLEANUP_AFTER_UPLOAD=False` giữ cache. Data batch ở `WORK/batch_data`, weights/source/CLIP cache/log được giữ. Cài trực tiếp Python Kaggle và giữ Torch/Torchvision có sẵn. Với JPG + map, Detic SwinB LVIS+COCO+ImageNet-21K (confidence 0.355) với vocab trong `configs/vocabularies/objects.txt`; encode/cache toàn bộ class một lần, mỗi ảnh một prediction cho mọi class, mask ở kích thước ảnh gốc. K-means Lab chỉ dùng pixel trong mask; counts tính từ instance. Một nhãn có nhiều instance được đếm riêng; zero chỉ có nghĩa khi nhãn đã được xử lý. Không bảo đảm độ đếm tuyệt đối hay đồng nhất instance giữa các nhãn gần nghĩa.
4. `06_extract_asr.ipynb` tạo transcript nếu chưa có; `07_embed_asr.ipynb` mặc định chỉ embed ASR. Nhánh caption bên trong chỉ phục vụ dữ liệu legacy. JSON OCR đã có có thể dùng lại; không chạy OCR lúc search.
5. `08_build_backend.ipynb`: tải artifact đúng range song song; không tải video gốc. tải hết JPG trong range cùng artifact trước khi build; tính màu 5×5 xong mới xóa JPG, không đưa JPG/video vào bundle. Build visual/shot/ASR FAISS + FP32 cache, màu 5×5, map_shot/map_asr, OCR/object Elasticsearch; xuất ES snapshot 8.18.0 và đóng/upload `backend/hierarchical-backend.zip`. Chỉ CPU, không host API.
6. `11_host_hierarchical.ipynb`: chỉ tải bộ đã index, kiểm SHA-256/FAISS/map/cache, restore ES snapshot rồi load và phục vụ API. Không build map, index, cache hay seed JSON. GPU 0 query embedding, GPU 1 reranker.

Nguồn chung nằm ở [drive_sources.json](../configs/drive_sources.json); helper rclone chọn remote theo backend Drive, không buộc tên iamtro. Root ASR/OCR kế thừa notebook cũ, chưa xác minh quyền truy cập bằng token hiện tại. Folder ASR embeddings được producer tìm/tạo theo tên dưới V3C root; host chỉ đọc và báo thiếu nếu producer chưa chạy. Không cần nhập thêm root ID. Notebook không thay đổi dữ liệu Drive ngoài upload artifact đầu ra đã chọn.

Drive dùng layout gần các embedding cũ: shot embedding root chỉ chứa `<video>.zip` (`<video>/<ordinal>.npy` và extraction.meta); folder Drive riêng `map_shot` dưới root dataset chứa `<video>.csv`; object root chứa `<video>.zip` với `<video>/objects/<frame>.json`, `<video>/masks/<frame>/<instance>.png`. Không có cây shots/ JSON metadata. Các file provenance chỉ dùng kiểm tra resume, không thay map_shot.

Composed query ghép ảnh + text ngay trong input model. Object có thể search độc lập hoặc prefilter semantic/hierarchical. Khi đủ dữ liệu, reranker chỉ đổi thứ tự K candidate. Xem [contract](HIERARCHICAL_SEARCH.md) cho JSON plan, API và kiểm tra. Các mục caption phía dưới là tương thích dữ liệu cũ, không phải bước của profile mới.

## Phân biệt dữ liệu và phạm vi search

Tài liệu này mô tả pipeline offline. Search runtime dùng `search_scope.py` → `RetrievalSystem.search_plan` → `plan_search.py` → backend với `retriever/common/candidate_filter.py`. Scope video/frame được áp dụng trước top-k, không sửa index chung và không yêu cầu build lại embedding khi đổi phạm vi. Pool ID chỉ được giải trong session; không phải tên index/dataset.

Contract scope/mode, chính sách mapping và checks ở [HIERARCHICAL_SEARCH.md](HIERARCHICAL_SEARCH.md). Notebook 08 build từ NPY/map; màu 5×5 đọc JPG đã tải sẵn, giữ đúng thứ tự metadata rồi xóa JPG sau khi thành công. Không chạy kiểm tra truyền tải đọc lại toàn bộ file. Artifact-only bundle ghi `media_included=false`; host không yêu cầu JPG/video. Notebook 09 đóng gói map vào cùng đường dẫn canonical để notebook 10 nạp trực tiếp. ASR transcript rỗng vẫn cần ZIP rỗng từ notebook 07; thiếu transcript không được coi là transcript rỗng.

Mapping gần biên khi segment không có frame đại diện là chủ đích; không xóa fallback để chỉ giữ frame nằm trong shot.

## Cây dữ liệu

```text
data/
├── videos/{V3C,LHE}/<video_id>.*
├── keyframes/{V3C,LHE}/<video_id>/<frame>.jpg
├── map_data/{map_keyframe,map_shot,map_asr}/{V3C,LHE}/<video_id>.csv
├── embeddings/embeddings_qwen3_vl_embedding_2b_vllm/
│   ├── keyframe/{V3C,LHE}/<video_id>/<frame>.npy
│   ├── asr/{V3C,LHE}/<video_id>/<segment_number>.npy
│   └── shot/{V3C,LHE}/<video_id>/<segment_number>.npy
└── database/faiss_qwen3_vl_embedding_2b_vllm/
    ├── keyframe/{V3C,LHE}/keyframe.faiss
    ├── shot/{V3C,LHE}/shot.faiss
    └── asr/{V3C,LHE}/asr.faiss
```

`01_extract_keyframe.ipynb` là notebook duy nhất cho luồng VLM/V3C hợp nhất, tạo keyframe, map và scene của V3C hoặc LHE. PKL PE-Core mà notebook tạo ra không thay cho file Qwen `.npy`. Dùng `02_embed_keyframe.ipynb` để tạo vector Qwen vLLM cho từng ảnh keyframe, và `07_embed_asr.ipynb` để tạo một vector riêng cho mỗi segment theo ordinal JSON: `asr/V3C/00001/000042.npy` hoặc `caption/V3C/00001/000042.npy`. Caption shot rỗng được map tới keyframe trước/sau gần nhất; chỉ segment text rỗng không tạo vector. Không trộn vector của V3C và LHE.

## Object JSON duy nhất

Ví dụ rút gọn với hai concept đã xử lý; production chỉ lưu counts dương; processed_labels giữ tên các concept đã xét:

```json
{
  "dataset": "V3C", "video_id": "00001", "keyframe_id": 3,
  "frame_idx": 120, "timestamp_sec": 4.0,
  "image_size": {"width": 1280, "height": 720},
  "objects": [{
    "id": 0, "label": "car", "score": 0.91,
    "bbox": [120, 200, 700, 600],
    "mask": "masks/V3C/00001/000003/0.png",
    "primary_color": "red",
    "colors": [{"name": "red", "ratio": 0.8}, {"name": "black", "ratio": 0.2}]
  }],
  "counts": [
    {"label": "car", "total": 1, "colors": {"red": 1}}
  ],
  "processed_labels": ["car", "person"]
}
```

bbox dùng tọa độ pixel xyxy của ảnh gốc. Mask PNG cùng kích thước ảnh, đen/nền và trắng/object. Màu ratio mô tả phân bố pixel trong mask; counts.colors đếm instance theo primary_color, không đếm pixel và không cộng mỗi màu của một vật thành nhiều vật. Đây là đếm detection trong một keyframe, không phải tracking hay số vật duy nhất xuyên video. Elasticsearch giữ summaries dương và processed_labels để biểu diễn zero mà không tạo hàng nghìn nested document rỗng.

## Build FAISS và vector cache

### Qwen 1024 chiều

Adapter Qwen dùng chung cho offline và query text/ảnh xuất 1024 chiều FP32 đã
normalize: kiểm tra vector native 2048, lấy prefix 1024 rồi normalize L2 lại.
Nhánh vLLM và SentenceTransformer cùng quy tắc; không sửa trọng số model hoặc
giả định đổi khai báo dimension sẽ tự đổi tensor. ASR/caption mới cũng nhận
1024 từ adapter; segment index cũ 2048 cần build lại, không được trộn hai loại.

File NPY 2048 đã có được chuyển từng file bằng `convert_embedding_file` trong
`src/embedding_extraction/utils/similarity.py`. Chỉ file 2048 được ghi lại
nguyên tử thành 1024 đã normalize; file 1024 hợp lệ không bị ghi lại. File sai
shape, NaN/Inf, prefix zero hoặc 1024 chưa normalize bị báo lỗi và giữ nguyên.
Không cần chạy model hay tải ZIP gốc lại. ZIP cache gốc không bị sửa.
Notebook 08 gọi cùng conversion trước khi build cho keyframe/shot/ASR trong đúng
dataset/range. Chỉ chuyển bản NPY local đã giải nén; file 1024 hợp lệ không bị ghi
lại, không upload đè vector nguồn Drive. Có progress và tổng số file chuyển/giữ.

Notebook `09_build_visual_index.ipynb` có thêm cell sau kiểm kê, trước build để
chuyển file và khôi phục biến từ `inventory.csv` sau restart. Chạy cell này
rồi bước 3/4/5; không giải nén lại ZIP gốc sau khi chuyển nếu không định chạy
lại conversion. Cell kiểm kê nguồn nhận 1024 hoặc legacy 2048; builder Qwen
chỉ nhận file 1024 theo `index.expected_dimension`.

Builder ghi FAISS, CSV và cache theo batch 1024 vector, không giữ ma trận toàn
dataset hay reconstruct cache bằng cách load thêm một index. RAM chủ yếu dành
cho FAISS; preflight kiểm RAM khả dụng (gồm giới hạn container trên Linux) và
disk trước build. Không tự đổi loại index, metric hoặc HNSW settings. Đây là
ước lượng phòng ngừa, không bảo đảm tránh mọi OOM. Không sửa thứ tự ID/metadata.

Kiểm thử: `python -m unittest tests.test_qwen_dimensions tests.test_portable_index -v`.
Notebook `10_host_visual.ipynb` tải ZIP đã build từ Drive rồi giải nén
vào repo/data, kiểm tra và dùng lại bộ FAISS/metadata/cache 1024, không build lại.
Xem [hướng dẫn notebook](../notebooks/README.md#visual-backend-dùng-zip-đã-build).
Các notebook embedding/host chính đều kiểm tra 1024 chiều; không trộn bộ vector legacy chưa chuyển đổi.

### Di chuyển bộ index giữa các nền tảng

Giữ nguyên `backend/configs/` và cây `data/` của repo. Metadata visual mới
lưu `keyframe_path`, `embedding_path`, `map_path` tương đối từ `backend/`,
dùng dấu `/`, ví dụ `../data/keyframes/V3C/00001/000123.jpg`. Builder resolve
input/output từ backend, không theo cwd. `FaissIndex` resolve metadata một
lần khi nạp trước khi tạo records cho các retriever. Temporal không tự đoán
root từ vị trí module.

Config và các tham số đường dẫn của pipeline dùng chung mốc `backend/`;
đường dẫn tuyệt đối được phép dùng làm input/output lúc chạy. Artifact metadata
visual trên đĩa chỉ lưu relative. Loader không dò root khác, không tự sửa metadata
cũ và không kiểm tra xem bản dữ liệu cũ còn tồn tại để dùng thay bản hiện tại.
File thiếu vẫn là lỗi dữ liệu thiếu. Dữ liệu trên ổ Windows khác backend cần
đưa về cấu trúc repo trước khi xuất relative.

Nếu có metadata cũ chứa absolute, chuyển CSV riêng một lần bằng backend gốc
được chỉ định rõ, kể cả backend gốc đã bị xóa hoặc thuộc nền tảng khác:

```bash
python -m scripts.retrieval.run --task relativize-metadata --metadata-path ../data/database/old-metadata.csv --source-backend /content/event-retrieval-system/backend --output ../data/database/metadata-relative.csv
```

Với nguồn Windows, dùng `--source-backend "D:/event-retrieval-system/backend"`.
Lệnh không đổi FAISS, vector cache, ID hoặc thứ tự dòng; không ghi đè CSV đầu vào.
Sau khi kiểm tra output, thay CSV metadata tương ứng bằng bản đã chuyển. Không
chạy chuyển đổi lại cho output notebook mới: notebook đã xuất đúng relative.

Chuyển cùng bộ `keyframe.faiss`, `metadata.csv`, `vectors_fp32.npy`: ID và thứ
tự dòng phải khớp nhau. Cache FP32 dùng lại giữa các máy; không tạo lại theo
CPU/GPU. Đổi dữ liệu/thứ tự index mới cần xuất lại bộ tương ứng. Môi trường
đích cần FAISS tương thích.

Notebook `09_build_visual_index.ipynb`: tải embedding/map từ Drive → kiểm tra và
giải nén → build visual FAISS/cache → reload, self-query 10 vector và đo thời
gian → đóng `event-retrieval-system.zip`. ZIP có trực tiếp `data/`; giải nén
vào gốc repo đích. Không tải ảnh/video hoặc publish public tự động. Đóng toàn
bộ data hiện có, kể cả range khác; cache tải/credentials nằm ngoài data.
Warm-up tách khỏi 10 query đo; không đo encode ảnh/text hay chất lượng semantic.
Kiểm thử relocation/cache/temporal: `python -m unittest tests.test_portable_index -v`.
Kiểm thử preprocess, color, HTTP media và segment index:
`python -m unittest tests.test_path_contract -v`.

Luồng OCR mặc định thống nhất: `data/keyframes` → `data/ocr_raw` (extract) →
`data/ocr` (postprocess) → Elasticsearch. Trong mỗi thư mục, giữ nhóm V3C/LHE
và video ID. Config nằm tại `backend/configs/ocr_extraction.yaml`; chạy extract,
post và index từ backend bằng `python -m scripts.ocr.extract.run`,
`python -m scripts.ocr.post.run`, `python -m scripts.ocr.index.run --dataset v3c`.
Thay đổi config không di chuyển/xóa dữ liệu OCR cũ. Nếu đã có JSON hoàn chỉnh,
đặt chúng dưới `data/ocr/<DATASET>/` để index, không cần trích xuất lại ảnh.
ZIP data không chứa Docker volume Elasticsearch: máy đích cần nạp JSON vào
Elasticsearch hoặc phục hồi ES snapshot riêng. Không cần chạy OCR lại từ đầu.

Qwen đặt hậu tố thư mục theo engine thực tế đã load, chỉ một lần:
`embeddings_qwen3_vl_embedding_2b_vllm/keyframe/<DATASET>/<video>/<frame>.npy`.
Nếu log notebook hiện `_vllm_vllm` rồi báo thiếu vector, cập nhật
`src/embedding_extraction/pipeline/extract_embeddings.py` trong checkout Kaggle;
đó là lỗi đường dẫn output, không chứng minh ZIP keyframe hỏng. Lỗi extraction
Qwen được truyền ra CLI để job không báo thành công khi chưa ghi đủ vector.
Notebook chuẩn bị 08 build visual FAISS và cache từ vector vừa tải. Host 11 chỉ load bộ đã index; không build lại khi khởi động. Khi tự build lại FAISS ngoài
notebook, cần build lại cache cùng lần để giữ đúng thứ tự vector/metadata.

Chạy từ thư mục `backend/` sau khi có embedding `.npy` và map CSV:

```bash
python -m scripts.retrieval.run --task build-index --dataset v3c
python -m scripts.retrieval.run --task build-vector-cache --config configs/app.yaml --dataset v3c --dtype float32
python -m scripts.retrieval.run --task build-index --dataset lhe
python -m scripts.retrieval.run --task build-vector-cache --config configs/app.yaml --dataset lhe --dtype float32
```

`configs/indexing.yaml` giới hạn input V3C ở source group `V3C`, LHE ở `LHE`. Nếu dataset chưa có vector, lệnh build báo lỗi thay vì tạo index trộn hoặc rỗng. API nạp index riêng từng dataset từ `faiss_qwen3_vl_embedding_2b_vllm/keyframe/<DATASET>/`; ASR/caption ở các thư mục cùng cấp tương ứng. V3C vẫn là dataset mặc định.

## Trích xuất ASR

Từ `backend/`, chạy Faster-Whisper trên video trong `../data/videos/{V3C,LHE}/`:

```bash
python -m scripts.asr.extract.run --dataset v3c
python -m scripts.asr.extract.run --dataset lhe --video-id LHE01
```

Lệnh dùng model đa ngôn ngữ `Systran/faster-whisper-large-v3` với `compute_type: int8` theo `configs/asr_extraction.yaml`. `language: null` để Faster-Whisper tự nhận diện ngôn ngữ của từng video. Model được tải một lần rồi xử lý lần lượt các video chưa có kết quả; cần CUDA/cuDNN tương thích với Faster-Whisper để chạy cấu hình GPU. Mỗi video tạo `../data/asr/<dataset>/<video_id>.json`, gồm các đoạn `{video_id, start, end, transcript}` mà ASR indexer đọc trực tiếp. Dùng `--overwrite` để tạo lại file đã có.

Sau khi tạo JSON, lập chỉ mục theo dataset:

```bash
python -m scripts.asr.index.run --dataset v3c
python -m scripts.asr.index.run --dataset lhe
```

Trên Kaggle, `notebooks/06_extract_asr.ipynb` tải video V3C từ Drive theo dải ID và ghi JSON lên Drive theo lô 10 video. Notebook gọi cùng script với `--input-dir` và `--output-dir` để dùng thư mục tạm cho từng lô; model cache được giữ lại giữa các lô. Môi trường Kaggle chỉ cài `faster-whisper` khi cần, không tạo venv hay cài toàn bộ requirements của backend.

## Elasticsearch cho OCR và ASR

OCR và ASR là hai nguồn tùy chọn dùng Elasticsearch làm text database. Trên `vbs-dev` cả hai đang tắt (`ocr: null`, `asr: null` trong `configs/app.yaml`) vì chưa có data; bật lại bằng cách trỏ tới config tương ứng:

```yaml
ocr:
  config_path: configs/ocr_extraction.yaml
asr:
  config_path: configs/asr_extraction.yaml
```

### Chạy Elasticsearch trên máy mình

Không cần ai host hộ. ES 8.18 chạy bằng Docker, cấu hình nằm ở `backend/docker-compose.yaml`:

```bash
cd backend
docker compose up -d elastic          # chỉ ES, nhẹ (~1.2GB RAM)
# hoặc kèm Kibana để xem index bằng UI:
docker compose up -d
```

Kiểm tra: `curl http://localhost:9200/_cluster/health` trả `"status":"green"`.

Mặc định `configs/ocr_extraction.yaml` và `configs/asr_extraction.yaml` đã trỏ `localhost:9200`, nên sau `docker compose up` là dùng được ngay, không sửa file nào. Muốn trỏ máy khác thì override bằng biến môi trường, đừng sửa YAML đã commit:

```bash
ES_HOST=192.168.1.50 ES_PORT=9200 python -m scripts.ocr.index.run --dataset v3c
```

Dữ liệu ES nằm trong Docker volume `backend_esdata`, giữ lại qua các lần restart. `docker compose down -v` sẽ xoá sạch và phải seed lại.

### Seed dữ liệu

Sau khi có JSON từ bước extract (`data/ocr/<DATASET>/<video_id>.json` và `data/asr/<DATASET>/<video_id>.json`), chạy từ `backend/`:

```bash
python -m scripts.ocr.index.run --dataset v3c
python -m scripts.asr.index.run --dataset v3c
```

Dùng `python -m` (không phải `python scripts/...`) để `src` nằm trong `sys.path`. Index name lấy từ `datasets.available.<dataset>.{ocr,asr}_index` trong `configs/app.yaml` — hiện là `ocr_v3c`/`asr_v3c` và `ocr_lhe`/`asr_lhe`, nên mỗi dataset tách index riêng.

Script in `Total documents: <n>` khi xong. Nếu in `0` trong khi vừa index thì đó là lỗi refresh, không phải thiếu data.

Chạy lại lần hai sẽ **cộng dồn**, không thay thế: script chỉ tạo index nếu chưa có, nên document cũ vẫn nằm đó và số đếm tăng gấp đôi. Thêm `--recreate` để xoá index trước khi seed:

```bash
python -m scripts.ocr.index.run --dataset v3c --recreate
```

### Kiểm tra đã seed đúng

```bash
curl "http://localhost:9200/_cat/indices?v"
```

Hoặc search tay, dùng cùng index với API:

```bash
python -m scripts.ocr.search.run --dataset v3c
python -m scripts.asr.search.run --dataset v3c
```

Script in ra URL, index name và số document trước khi vào vòng nhập query. Nếu `documents: 0`, seed chưa chạy. Nếu `reachable: false`, ES chưa lên.

### Trạng thái qua API

`GET /api/health` và `GET /api/config` trả khối `ocr`/`asr` gồm `configured`, `available`, `url`, `index`, `reachable`, `index_exists`, `documents`, `error`. Dùng để phân biệt ba trạng thái: chưa bật (`configured: false`), bật nhưng index rỗng (`documents: 0`), và ES chết (`reachable: false`).

## Chạy dịch vụ

Backend dùng vLLM server riêng cho Qwen; xem `requirements-vllm.txt`. Notebook `notebooks/08_build_backend.ipynb` tải dữ liệu theo dataset/range và build các index cần thiết trước khi khởi chạy API. Nếu thiếu index hoặc dịch vụ cần thiết, dataset tương ứng sẽ không sẵn sàng.

Frontend đọc danh sách dataset từ `/api/config`, cho phép chọn V3C hoặc LHE. URL media có dạng `/keyframes/LHE/...`, `/videos/LHE/...`, `/mapkeyframes/LHE/...` hoặc URL từ host media riêng. OCR, ASR và color là các nguồn tùy chọn với index tách riêng theo dataset; xem mục Elasticsearch ở trên để bật và seed.

Map ASR có folder Drive riêng `map_asr` (ID ở catalog), được upload sau khi chuẩn bị alignment ở 08. Map shot dùng `map_shot`, không dùng map_shots hoặc nhét CSV vào root shot embedding. ID folder được lấy từ rclone và cache vào catalog, không tự đoán.

## Runtime scoring và step plans

Không cần sinh lại embedding để dùng step pipeline hoặc scoring mới. Notebook 08 kiểm tra shot mapping phủ đủ keyframe và ghi runtime_scoring vào manifest; ASR context có thể thiếu ở từng frame. Notebook 11 chỉ tải/verify/restore/load, công bố policy [0,1], missing=.1, T=.1. Chỉ các nguồn plan chọn mới có trọng số. Toàn range không có ASR thì chọn profile shot-only; không tạo index/điểm ASR giả. Chi tiết thao tác retrieve/filter/attach/score/fuse ở HIERARCHICAL_SEARCH.md.


Notebook 00–11 now share `scripts/notebook_runtime.py` for stable workspaces,
private Drive configuration, resolved rclone binaries, stamped environments and
checked uploads. See `backend/notebooks/README.md` for paths and per-profile
exceptions. Progress is rendered by `scripts/notebook_progress.py` using persistent
notebook bars and bounded stage logs. Preparation 08 builds all artifacts; host 11
only restores the prebuilt bundle. Reranking services may be warm on GPU 1, but
inference happens only on an explicit rerank request.
