# Frontend

Test backend mock và chat Codex: chạy mock server cổng 8001 rồi `npm run dev:mock`. Bật **Reasoning** ở thanh search để chat với Codex; model và mức suy luận chọn trong cùng popup. **Assistant log** nằm trong sidebar trái. Xem [hướng dẫn](../backend/docs/MOCK_SERVER.md). Chế độ này dùng `.env.mock`, giữ nguyên `.env`.

Giao diện React 19 + Vite 8 cho tìm kiếm video V3C, LHE và MVK. Cần Node.js 22.12+ (hoặc Node 24). Dependency nằm trong `package.json` và `package-lock.json`; frontend không dùng `requirements.txt` Python.

## Thanh tìm kiếm và assistant

Chữ cố định trên UI dùng tiếng Anh: nút, tiêu đề, tooltip, trạng thái và thông báo
do frontend tạo. Tiêu đề plan dùng tiếng Anh theo đúng chức năng, ví dụ `Semantic Search · Man
holding a cup` hoặc `Semantic Search → OCR Filter · COFFEE sign`. Phản hồi agent
vẫn dùng tiếng Việt; nội dung query giữ nguyên theo chiến lược tìm.

Agent diễn giải ngắn mục tiêu, tách sự kiện/điều kiện khi cần, rồi giải thích từng
plan bằng 1–2 câu: query gì, search/lọc theo thứ tự nào và số kết quả thực tế.
Phải phân biệt mô tả semantic với điều kiện lọc cứng, không chỉ nói chung chung. `then` thường có thể nằm trong một mô tả shot; `THEN` hoa dùng làm
connector tách event/keyframe theo thứ tự. Khi backend chạy nốt plan sau câu trả
lời sớm, sự kiện `delta` với `replace=true` thay câu kết bằng giải thích cập nhật,
không thêm một câu kết cũ và mới nối nhau; các pool vẫn hiển thị ngay khi xong.

- Lưới kết quả cố định 8 cột, không có thanh chỉnh số cột. Kết quả sequence
  Temporal/ASR/Shot có Group view (nhóm theo video) và Flat view (sequence theo
  thứ hạng ở trái, preview video ở phải). Preview dùng chung player/dải keyframe
  của modal; dùng thanh tìm kiếm chính ở đáy màn hình, kết quả cuộn khuất dần
  sau composer và bị cắt ở mép trên. Queue kéo thả được trong màn hình, nhớ vị trí
  trên trình duyệt. Giữ video khi chọn đoạn khác cùng video và đánh dấu tất cả sequence
  của video đó trong kết quả hiện tại bằng heat timeline có thể bấm để nhảy đoạn.

- Chế độ xem được giữ riêng cho ảnh đơn (Grid/Group) và sequence (Flat/Group).
  Chuyển search mode không tự đổi bố cục của pool đang xem; kết quả mới và loại
  bố cục được hiển thị cùng nhịp, không defer riêng danh sách ảnh.

- Group view của Semantic/Auto và các kết quả ảnh đơn dùng một hàng cuộn ngang
  cho mỗi video, 8 ảnh trong vùng xem và nút trái/phải như Temporal; không xổ
  thêm hàng xuống dưới. Vùng fade kết quả thu hẹp quanh mép trên composer chính.

- Flat sequence, Similarity và search trong video modal chỉ mount các hàng gần
  vùng đang xem; chiều cao hàng được đo theo card thật, giữ nguyên mọi frame và
  thứ hạng. Group view tạm bỏ card của các nhóm ngoài vùng cuộn nhưng giữ chỗ đã
  đo. Surrounding tiếp tục dùng grid ảo hóa. Player bị modal khác che sẽ tạm dừng;
  bấm Play để tiếp tục khi quay lại. Search trong modal được tách khỏi cập nhật
  thời gian phát. Style light mode và các quy tắc render này ở
  `components/ResultPerformance.css`.

- **Shot** (`Ctrl+6`) tìm trực tiếp trên shot embedding, trả từng shot kèm dải
  keyframe và khoảng thời gian; phát từ đầu shot, giống cách dùng ASR.

- Thanh search luôn mở rộng, cao tối thiểu 132 px; cùng style ở trang chủ và trang kết quả.
- Reasoning tắt: chọn retrieval model và search mode. Reasoning bật: dùng Codex, chỉ giữ toggle và popup model/effort; không có Account default hoặc chọn số worker trên UI.
- Model, mức mặc định và các mức effort hợp lệ lấy từ backend. Worker dùng cùng model/effort với coordinator; frontend đặt giới hạn 3 worker nội bộ.
- Assistant log thay thế nội dung menu khi mở sidebar trái; Back to menu/Close quay về menu và giữ lịch sử. Chat Reasoning nhập/gửi/dừng ở thanh search chính; search semantic trong video modal độc lập với chat. Nội dung assistant và worker được render Markdown.
- Log chat dùng bong bóng người dùng và câu trả lời thoáng theo hướng Gemini.
  Khi chờ, biểu tượng trợ lý có vòng xoay nhẹ và dòng trạng thái; hoạt động tool/
  tìm kiếm mặc định thu gọn, bấm mở để xem. Tôn trọng reduced motion; không thêm
  bước giả hoặc tự mở chi tiết mỗi khi stream cập nhật.
- Trang kết quả cho ảnh cuộn phía sau composer nổi. Composer cách đáy 18 px, nền rõ và không đổi độ mờ khi không tương tác. Tiến trình hiển thị trong timeline của assistant; Stop màu đỏ. Queue màu xanh kéo thả được và nhớ vị trí.
- Style composer hiện tại nằm ở `SearchBar.css`; log ở `AgentChat.css`, Markdown ở `AssistantMarkdown.css`, popup ở `AgentReasoningPicker.css`. Tránh thêm các lớp ghi đè composer vào `index.css`.

Ảnh tham chiếu nằm thành hàng attachment trên textarea; nút Refine ở keyframe thêm ảnh để nhập yêu cầu hiệu chỉnh. Tối đa sáu ảnh; Semantic/Auto gửi chung ảnh + text. Không chèn ảnh vào giữa text hay tự thêm AND. Object search/count/filter hiện qua Reasoning plan (`object_conditions`); API trả mask_annotations chỉ cho instance khớp điều kiện object; một nút Object masks trên thanh kết quả bật/tắt tất cả mask có sẵn. Không có nút object riêng trên ảnh, không tự tải toàn bộ object và không tự bật mask. Icon Refine dùng chung cho lưới, hàng nhóm video, ASR/temporal, ảnh tương tự/lân cận và panel chi tiết. Demo đánh dấu MOCK, không phải kết quả detector thật. Caption đã được bỏ khỏi menu chính; dữ liệu cũ vẫn đọc được ở backend.

## Scope và pool trong agent thật

`AgentChat.jsx` gửi dataset/video_ids làm giới hạn session và pool đang chọn làm context. Agent đăng ký scope riêng cho từng plan; chọn pool không tự giới hạn truy vấn mới. `parent_pool_id` là nhánh lịch sử; `scope_pool_id` là pool làm phạm vi.

Assistant log hiển thị scope từng plan, pool nguồn và `resolved_scope` (video IDs, số frame) sau thực thi; có thể chọn xem lại pool đã hoàn tất. Phân biệt “Trong các frame của pool” (chỉ frame cũ) và “Trong các video của pool” (có thể tìm frame mới). `pool_frames` hỗ trợ semantic/hierarchical/object/OCR/pipeline; không tự đổi mode khi backend từ chối. Mock demo không chứng minh các hành vi retrieval thật.

Xem [contract backend](../backend/docs/HIERARCHICAL_SEARCH.md) và [AGENTS.md](../AGENTS.md) để tiếp tục triển khai.

## Chạy và kiểm tra

```powershell
cd frontend
Copy-Item .env.example .env
npm ci
npm run dev
```

Đặt `VITE_API_BASE_URL` trong `.env` trỏ tới backend (mặc định `http://127.0.0.1:8000`). Sửa biến `VITE_*` xong cần khởi động lại Vite. Lệnh có sẵn: `npm run build`, `npm run lint`, `npm run test:ui-mocks`, `npm run test:agent` (stream và chọn model/effort), `npm run build:mock`.

## File tham gia luồng chính

| Vị trí | Vai trò |
| --- | --- |
| `src/main.jsx`, `src/App.jsx` | Mount ứng dụng, state/UI chính, chọn dataset, tìm kiếm và xem kết quả. |
| `src/components/` | Thanh tìm kiếm, bộ lọc, grid/card, detail, các modal media, settings và queue nộp bài. |
| `src/hooks/useRetrievalSearch.js` | State và yêu cầu tìm kiếm; bỏ qua response cũ khi có request mới. |
| `src/config/searchModes.js` | Mode hiển thị và phím tắt: semantic, temporal, auto, OCR, ASR, Shot, hierarchical, color. |
| `src/components/AgentChat.jsx`, `AgentReasoningPicker.jsx`, `AssistantMarkdown.jsx` | Chat, model/effort và Markdown. |
| `src/api/agentAPI.js`, `src/utils/agentModels.js` | NDJSON và chuẩn hóa lựa chọn model/effort. |
| `src/api/retrievalAPI.js` | Gọi backend, chuẩn hóa kết quả và giải URL media. |
| `src/api/submissionAPI.js`, `godmodeAPI.js`, `googleTranslate.js` | DRES, relay God Mode; `googleTranslate.js` là helper dịch riêng. |
| `src/api/mediaUrls.js` | Quy tắc tạo URL keyframe, video, map theo dataset. |
| `src/mocks/searchScenarios.js`, `scripts/validate-mock-scenarios.mjs` | Kịch bản mock và kiểm tra dữ liệu UI. |

Backend phải có index/model và data root phù hợp để search thật; xem [README backend](../backend/README.md).

## Phát video và dải keyframe

Video modal có semantic search giới hạn đúng video đang mở: search và card kết
quả gốc ở bên trái, player/dải keyframe ở bên phải. Chọn hoặc Play một kết quả
tua player đến timestamp của keyframe và căn giữa dải ảnh. Search dùng cùng API,
model/translation và video prefilter hiện có, request độc lập với search chính;
đóng modal hủy request. Ô search trong từng nhóm video đã bỏ.

`VideoModal` được dùng chung cho kết quả tìm kiếm, Preview video và Queue. Bên dưới
video là dải ảnh `VideoKeyframeStrip` được virtualize; timeline ruler/zoom/range cũ
đã bỏ. Bấm ảnh để tua, khi phát thì ảnh active và dấu sao tự đổi theo thời gian;
ảnh được căn giữa và dừng cuộn tự nhiên ở hai đầu. Nhãn trên ảnh là `keyframe_id`,
khác với decoded `frame_idx` trong header/Copy ID. Các nút seek-step, Exact ms,
Copy ID, Queue, Submit và native controls được giữ lại.

`getVideoKeyframes` lấy metadata/thumbnail từ API, giải URL bằng `mediaUrls` và các
biến host media hiện có. Backend thật lấy từ metadata index của dataset; mock lấy
từ CSV trong cùng data root và gắn cờ rõ khi fallback sang timing giả lập. FE không
đọc đường dẫn ổ đĩa hay CSV trực tiếp. `npm run test:video` kiểm tra chọn keyframe,
căn giữa ở hai đầu, danh tính keyframe và URL ảnh qua host media.

## Biến môi trường và media

Sao chép [.env.example](.env.example) rồi đặt các URL cần dùng:

`.env` là cấu hình riêng của máy, được `.gitignore` bỏ qua; không commit tài khoản
hoặc URL tunnel cá nhân. `.env.example` và `.env.mock` vẫn được đưa vào Git để
máy khác có thể cấu hình và chạy mock. Việc ngừng theo dõi `.env` không xóa các
phiên bản của file đã tồn tại trong lịch sử Git.

```dotenv
VITE_API_BASE_URL=http://127.0.0.1:8000
VITE_KEYFRAMES_BASE_URL=http://127.0.0.1:8000/keyframes
VITE_VIDEOS_BASE_URL=http://127.0.0.1:8000/videos
VITE_MAP_KEYFRAMES_BASE_URL=http://127.0.0.1:8000/mapkeyframes
VITE_MASKS_BASE_URL=http://127.0.0.1:3174/masks
```

Các loại media có thể dùng host riêng, bao gồm PNG mask qua `VITE_MASKS_BASE_URL`. Mỗi URL trỏ tới thư mục chứa folder dataset; frontend tự ghép `/V3C/` hoặc `/LHE/` rồi tới relative path API trả về (`image_rel_path`, `video_rel_path`, `map_rel_path`). Local API phục vụ `data/keyframes/{V3C,LHE,MVK}/`, `data/videos/{V3C,LHE,MVK}/`, `data/map_keyframes/{V3C,LHE,MVK}/` qua `/keyframes/`, `/videos/`, `/mapkeyframes/` khi các thư mục đó tồn tại lúc khởi động. Ví dụ `data/keyframes/V3C/00001/000001.jpg` có URL `http://127.0.0.1:8000/keyframes/V3C/00001/000001.jpg`. Không dùng đường dẫn ổ đĩa Windows trong trình duyệt. Server video cần phục vụ đúng tên/đuôi file và hỗ trợ HTTP range để tua.

Nếu dùng `http-server` riêng cho media, chạy từ gốc repo:

```powershell
npx http-server ./data -p 3174 --cors
```

`--cors` cần cho fetch ảnh Refine/Rerank và PNG mask từ frontend khác port.
Ảnh vẫn có thể hiển thị bằng thẻ img khi thiếu CORS, nhưng thao tác đọc bytes sẽ
bị trình duyệt chặn. Frontend chỉ gửi header bỏ trang cảnh báo ngrok cho URL ngrok,
không gửi header đó tới media localhost.

Nếu một base URL để trống, frontend dùng URL localhost do backend trả về cho loại media đó. Các biến media chọn host theo **loại media**; host được chọn phải chứa dataset đang xem. Cấu hình không tự thử host khác khi server trả 404. Các biến DRES (`VITE_SUBMISSION`, `VITE_TEAM_ID`, `VITE_TEAM_PASSWORD`, `VITE_DRES_EVALUATION_ID`), relay (`VITE_GODMODE_ENDPOINT`), dịch (`VITE_GOOGLE_TRANSLATE`) và debug nằm trong `.env.example`. Mọi giá trị `VITE_*` được đưa vào bundle trình duyệt, nên không đặt bí mật dài hạn ở đó.


Mask là media tĩnh, độc lập API search. Backend trả `mask_rel_path`, ví dụ
`V3C/00001/000003/0.png`; frontend ghép với `VITE_MASKS_BASE_URL`. Local cần có
`data/masks/V3C/00001/000003/0.png` cùng bộ dữ liệu đã extract. Chạy từ root repo:

```powershell
npx --yes serve data --listen 3174 --cors
```

Đặt `VITE_MASKS_BASE_URL=http://127.0.0.1:3174/masks` rồi restart Vite.
Frontend chỉ tải PNG khi bật Object masks, vẽ đúng vùng segmentation và không vẽ
bbox thay thế. URL endpoint mask kiểu cũ cũng được quy đổi sang host local.
Nếu base mask để trống, URL backend vẫn dùng được. PNG được fetch trước để hỗ trợ
CORS/ngrok rồi hiển thị bằng blob URL; lỗi HTML/404 không bị coi là mask.

Ảnh tham chiếu trong chat và ảnh candidate cho Rerank được frontend lấy qua cùng
resolver media local của lưới kết quả rồi gửi bytes qua endpoint backend. Server
không cần bản JPG/video của corpus. Với rerank trong agent, client phản hồi
`media_request` bằng một request multipart chứa tất cả file ảnh theo đúng thứ
tự ID, không đổi nguồn media. Nút Rerank cũng gửi toàn bộ file trong một request
multipart; JSON chỉ chứa query/ID/options, không chứa ảnh base64. Media host
local cần cho phép CORS để trình duyệt đọc ảnh (mỗi ảnh tối đa 2 MiB).

Backend giữ bytes ảnh candidate trong RAM, đưa trực tiếp vào DALI theo microbatch;
không ghi rồi đọc lại file ảnh rerank. Parser multipart có thể tự spool upload lớn.

Thumbnail không chèn nhãn điểm/Object match/Reranked/MOCK lên ảnh; thông tin
trạng thái vẫn nằm ở toolbar và banner mock chung. Nút Like/Dislike và Play chỉ
hiện khi hover hoặc focus bằng bàn phím, áp dụng cả ảnh đơn và sequence.
