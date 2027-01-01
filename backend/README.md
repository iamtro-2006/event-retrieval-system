# Backend

Để test UI/chat/tool mà không tải model, dùng [mock server + Codex](docs/MOCK_SERVER.md) trên cổng 8001. Điểm vào độc lập: `mock_server:app`. Dùng `requirements-mock.txt` và môi trường `.venv-mock`; không cần cài dependencies GPU. Đây chỉ là chế độ mock. Backend thật có agent gọi `RetrievalSystem.search_plan` và dùng skill `hierarchical-video-search`; xem [HIERARCHICAL_SEARCH.md](docs/HIERARCHICAL_SEARCH.md). Hướng dẫn clone/chạy trên máy khác, model/effort và kiểm thử nằm trong tài liệu trên.

FastAPI phục vụ tìm kiếm video theo nội dung hình ảnh (semantic), chuỗi sự kiện (temporal), chữ trong khung hình (OCR), lời thoại (ASR), cùng fusion, color, multimodal và DRES. Ví dụ lệnh dưới đây bắt đầu ở gốc repo và chuyển vào `backend/`.

## Điểm vào và cấu hình

- `src/api/main.py` tạo ASGI `app`, nạp `CONFIG_PATH` (mặc định `configs/app.yaml`) trong lifespan, tạo `RetrievalSystem` riêng cho V3C, LHE và MVK rồi lưu vào `app.state`. `main.py` ở gốc backend re-export cùng app.
- `configs/app.yaml` định nghĩa dataset, model semantic đang bật, index, media roots và tính năng runtime. `configs/ocr_extraction.yaml` và `configs/asr_extraction.yaml` được nạp cho OCR/ASR lúc chạy; `embeddings.yaml`, `indexing.yaml`, `kf_extraction.yaml` phục vụ pipeline offline.
- Media local được xếp theo loại và dataset: `../data/keyframes/{V3C,LHE,MVK}/`, `../data/videos/{V3C,LHE,MVK}/`, `../data/map_data/map_keyframe/{V3C,LHE,MVK}/`. API phục vụ các root này qua `/keyframes`, `/videos`, `/mapkeyframes` khi thư mục tồn tại lúc khởi động. Frontend có thể trỏ mỗi loại media sang host riêng.
- Một model chỉ dùng được khi `enabled`, checkpoint và index tương ứng đều sẵn sàng. API có thể khởi động khi thiếu model/index, nhưng endpoint tìm kiếm của dataset không build được sẽ trả 503. OCR/ASR phụ thuộc Elasticsearch và có thể vắng mặt.
- `Qwen/Qwen3-VL-Embedding-2B` là model semantic ảnh/text duy nhất của cả V3C và LHE, dùng vLLM qua server riêng. Model trả native 2048 chiều; adapter dùng chung lấy 1024 chiều đầu rồi normalize lại cho text/ảnh. Mỗi dataset có FAISS/cache 1024 chiều riêng. Chuyển file 2048 cũ và build lại index/cache trước khi dùng backend mới; xem [pipeline](docs/PIPELINE_GUIDE.md). OCR dùng pipeline khác.

## Cài và chạy

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn src.api.main:app --reload --port 8000
```

`requirements.txt` là danh sách Python chung của backend; có gói PyTorch/CUDA, OCR và model nặng nên cần môi trường tương thích. PE-Core đã được pin trong cùng file; xem [docs/PE_CORE.md](docs/PE_CORE.md) về model và license. Relay God Mode có lệnh cài tối giản riêng trong [docs/GODMODE_RELAY.md](docs/GODMODE_RELAY.md). Frontend dùng npm.

vLLM không nằm trong `requirements.txt`: chạy server bằng môi trường Linux/Python 3.12 riêng với `requirements-vllm.txt`. Backend chỉ cần `httpx` đã có trong requirements để gọi server. Nhờ đó vLLM tự chọn bộ PyTorch/CUDA phù hợp mà không ép thay các pin của backend. Cách chạy và chọn engine ở [PIPELINE_GUIDE.md](docs/PIPELINE_GUIDE.md).

Notebook 11 dùng bốn luồng OpenCV để resize ảnh trong RAM xuống tối đa 448px và mã hóa JPEG Q95. Backend lấy ảnh qua S3 GetObject với tối đa 48 worker. Mỗi lô 32 ảnh được gửi đến vLLM khi sẵn sàng.

`GET /api/health` kiểm tra trạng thái; `/docs` hiển thị OpenAPI. `docker-compose.yaml` khai báo Elasticsearch và Kibana cho chức năng cần Elasticsearch; không khởi chạy API.

## Search scope và agent thật

Đọc [AGENTS.md](../AGENTS.md) và [hợp đồng search/scope](docs/HIERARCHICAL_SEARCH.md) trước khi sửa. Agent thật dùng `/api/agent/chat` và ba tool `list_capabilities`, `register_plans`, `run_next_plan`. `scope` độc lập với `mode`: dataset, videos, pool_frames, pool_videos. Giới hạn video của session là giới hạn ngoài cùng; parent pool chỉ ghi nhận nhánh. Không search global top-k rồi mới lọc.

`pool_frames` hỗ trợ semantic/hierarchical/object/OCR/pipeline. Mapping gần biên khi thiếu keyframe đại diện là chủ đích, không phải lỗi cần loại bỏ.

API host tối giản dùng `requirements-retrieval.txt`; Detic offline và vLLM có requirements riêng. Shot trực tiếp thay caption trong host mới. Object conditions lọc trước recall/top-k; mask API phục vụ overlay; reranker tùy chọn giữ nguyên K. Nguồn Drive nằm trong `configs/drive_sources.json`, không nhập nhầm JPG root thành embedding root.

## Bản đồ mã nguồn

| Vị trí | Chức năng |
| --- | --- |
| `src/api/main.py`, `src/api/routers/`, `src/api/schemas/`, `src/api/legacy/` | Lifespan, endpoint, schema và adapter contract giao diện. |
| `src/retrieval/search_scope.py`, `src/retrieval/plan_search.py` | Giải scope và dispatch pipeline plan dùng chung, không chứa HTTP serialization. |
| `src/retrieval/retriever/common/candidate_filter.py` | Giới hạn video/frame theo request; không xử lý pool ID. |
| `src/retrieval/system.py` | Facade `RetrievalSystem`, `build_system()` và điều phối lúc khởi động. |
| `src/retrieval/retriever/common/` | Parse query, chọn mode, phối hợp nguồn và scoring. |
| `src/retrieval/retriever/{semantic_search,temporal_search,ocr_search,asr_search}/` | Pipeline đọc/search từng nguồn. |
| `src/retrieval/index/`, `src/retrieval/indexer/` | Truy cập index khi search và xây index offline; có FAISS, Elasticsearch, Milvus. |
| `src/keyframe_extraction/`, `src/embedding_extraction/`, `src/ocr_extraction/`, `src/asr_extraction/` | Pipeline tạo dữ liệu từ video/keyframe. |
| `src/color_retrieval/`, `src/query_enrichment/`, `src/translation/` | Tìm màu, enrichment tùy chọn, dịch query. |
| `src/utils/` | Config, thiết bị, log, seed, video I/O. |
| `scripts/` | CLI cho keyframe, embedding, OCR/ASR, index, truy vấn và chẩn đoán. |

Luồng offline chính: video → keyframe → embedding → FAISS; OCR, ASR và color có index riêng. Lệnh và cấu trúc dữ liệu ở [PIPELINE_GUIDE.md](docs/PIPELINE_GUIDE.md).

## API đang hoạt động

- UI hiện dùng `POST /api/search`, cùng `/api/search/fusion`, `/api/search/multimodal`, `/api/search/color`, `/api/similarity-search`, `/api/frame-info`, `/api/surrounding-frames`, `/api/video-preview`, `/api/video-keyframes` và `/api/video-ids` trong `routers/legacy_search.py`.
- `routers/search.py` cung cấp `/api/search/semantic`, `/temporal`, `/ocr`, `/asr`, `/auto`, `/advanced` và `GET /api/search/models` với schema riêng.
- `routers/plans.py` cung cấp `/api/search/plan`, `/api/search/shot`, `/api/search/caption`, `/api/search/hierarchical`, và các endpoint agent/session. Shot tìm trực tiếp embedding shot, trả segment ID/khoảng thời gian/keyframe đã map; scope được áp dụng trước top-k.
- Router khác cung cấp `/api/health`, `/api/config`, `/api/dres/login`, `/api/dres/submit`, `/api/speech/transcribe`, `/api/translate`.

Router lấy hệ thống đã build từ `app.state`. Khi thay đổi response cho UI, đối chiếu `frontend/src/api/retrievalAPI.js` và `frontend/src/App.jsx`. Cấu hình hiện tại dùng `v3c` và `lhe`, mặc định `v3c`.

### DRES task-aware submission (VBS 2027)

Log in, explicitly select an ACTIVE evaluation, and load its current task using
`POST /api/dres/current-task`. The frontend refreshes the task every five seconds.
Both submission routes require `evaluation_id`, `expected_task_name` and
`expected_task_type` in addition to the session. The backend checks evaluation
status and current task immediately before sending each answer. A mismatch returns HTTP 409.

- KIS-T, KIS-C and AVS submit one video and timestamp per click. Select another queued
  candidate for each additional AVS answer. Each request displays its own verdict.
- QA submits one non-empty text answer. God Mode publishes a verified result for a
  video answer with a `CORRECT` verdict.
- `INDETERMINATE` / HTTP 202 displays as pending. `UNDECIDABLE` has its own status.
- KIS-C type matching supports explicit KISC tokens and KIST with a KISC task name;
  the actual VBS 2027 KIS-C metadata still needs verification.

### DRES collection mapping (VBS 2027)

The outbound payload uses integer milliseconds for both `start` and `end`. MVK
submission names use four-digit padding, for example
`Ambon_Apr2012_000001` becomes `Ambon_Apr2012_0001`. V3C and LHE use their original
IDs. Retrieval, media paths and God Mode verified results use the original IDs for all datasets.

DRES resolves media by name by default. If the organizers require an explicit collection,
set the corresponding `DRES_V3C_COLLECTION_NAME`, `DRES_MVK_COLLECTION_NAME` or
`DRES_LHE_COLLECTION_NAME` in the environment of the backend or standalone relay.
See [`configs/dres.env.example`](configs/dres.env.example). The queue previews the
same JSON builder used by the selected backend or relay.

### DRES live testing with mock retrieval

Run the lightweight backend from `backend/`. Use a free port such as 8017 and
point `MOCK_DATA_ROOT` at a local mock keyframe catalog.

```bash
python -m pip install -r requirements-mock.txt
MOCK_DRES_LIVE=1 MOCK_DATA_ROOT=/path/to/mock-data GODMODE_DB_PATH=/path/to/test-godmode.sqlite3 \
  python -m uvicorn mock_server:app --host 127.0.0.1 --port 8017
```

Run the frontend from `frontend/`.

```bash
npm ci
VITE_API_BASE_URL=http://127.0.0.1:8017 VITE_GODMODE_ENDPOINT=http://127.0.0.1:8017 \
  npm run dev -- --host 127.0.0.1 --port 5173 --strictPort
```

Enter the organizer's URL and credentials in Retrieval Settings. Select an active
evaluation designated for testing by the organizers. With `MOCK_DRES_LIVE=1`,
the real DRES routes handle login, evaluation selection, verdicts and God Mode.
The mock catalog supplies the retrieval candidates. The default mock server
provides local test evaluations and labels its simulated verdicts `mock: true`.

## Tài liệu chuyên đề

- [HIERARCHICAL_SEARCH.md](docs/HIERARCHICAL_SEARCH.md): contract scope/mode, pool, mapping, ownership và regression checks.
- [ARCHITECTURE.md](docs/ARCHITECTURE.md): giải thích sâu thiết kế/pipeline; đối chiếu code hiện tại trước khi sửa.
- [PIPELINE_GUIDE.md](docs/PIPELINE_GUIDE.md): chuẩn bị dữ liệu và build index.
- [PE-Core](docs/PE_CORE.md) và [God Mode relay](docs/GODMODE_RELAY.md): hướng dẫn phần mở rộng.

## VLM keyframes

Luồng VLM hiện hành là bản hợp nhất V3C, dùng duy nhất
[`notebooks/01_extract_keyframe.ipynb`](notebooks/01_extract_keyframe.ipynb):
OmniShotCut clean_shot → lấy mẫu 3 FPS → GPU quality + PE-Core → P3 → dedup
shot kề nhau → JPEG/map. Code thuật toán ở `src/keyframe_extraction/`;
không còn notebook V3C thử nghiệm hoặc selector VLM cũ.

Sau sửa source, chạy `python scripts/keyframe_extraction/build_vlm_keyframes.py`
từ backend để đồng bộ notebook. Kiểm tra:
`python -m unittest tests.test_vlm_keyframes tests.test_vlm_remote_jobs tests.test_video_io -q`.
Chi tiết Kaggle, input và upload ở [notebooks/README.md](notebooks/README.md).

## Metadata cho trình phát video

`GET /api/video-keyframes` lấy ảnh và thời gian từ metadata FAISS của đúng dataset,
trả thêm `image_url`, `image_rel_path`, `fps` và chỉ số keyframe để FE dựng dải ảnh.
`keyframe_id` là chỉ số ảnh sparse; `frame_idx` là frame thật trong video. Helper
contract ở `src/api/legacy/video_keyframes.py`; serializer media hiện có vẫn tạo
đường dẫn tương đối theo root dataset. Không đọc CSV ở FE và không sửa thuật toán
retrieval. Mock có cùng contract, dùng CSV dưới `MOCK_DATA_ROOT` khi có mapping.

[Notebook 08](notebooks/08_build_backend.ipynb) chuẩn bị dữ liệu và index trên S3. [Host 11](notebooks/11_host_hierarchical.ipynb) nhận ZIP checkpoint từ S3. Xem [cách nối range](notebooks/README.md#08--drive--hugging-face).

Agent plan mới dùng `mode=pipeline` với các bước độc lập và hướng top_down/bottom_up. Scoring [0,1], context thiếu .1, exponential pooling riêng nguồn; xem contract HIERARCHICAL_SEARCH.md. Không đổi format vector hay yêu cầu encode lại corpus.
