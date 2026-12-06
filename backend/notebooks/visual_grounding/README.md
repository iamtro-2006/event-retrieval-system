# SAM3 visual grounding

Mở `01_demo_sam3_grounding.ipynb` bằng Colab/Jupyter có GPU. Notebook chạy độc lập,
không cần backend API và không thay notebook gốc `D:/visual_grounding_search.ipynb`.

## Các file

| File | Nội dung |
| --- | --- |
| `object.txt` | 618 nhãn vật thể phổ thông; một nhãn tiếng Anh mỗi dòng |
| `object-color.txt` | 7.416 prompt: 618 vật thể × 12 biến thể màu |
| `lvis_mapping.csv` | Đối chiếu đủ 1.203 LVIS ID: nhãn mới hoặc lý do loại |
| `01_demo_sam3_grounding.ipynb` | Chọn ảnh/vocab → SAM3 → mask, bbox, label, score → plot/export |

Bộ màu: **black, white, red, green, yellow, blue, brown, orange, pink, purple, gray**
và **multicolored**. Dùng `gray` duy nhất để tránh nhân đôi `gray`/`grey`.
Nhân vật dùng dạng `person wearing red clothing` thay vì `red person`;
`black`/`white` ở đây mô tả trang phục, không dùng làm nhãn sắc tộc.
`object.txt` giữ noun gốc; 12 biến thể màu cho mỗi noun nằm trong `object-color.txt`.

## Cách chạy

1. Chọn **Python 3.12**, NumPy **1.26.4**, PyTorch ≥2.7 và GPU/CUDA ≥12.6.
   Revision SAM3 này pin numpy>=1.26,<2; NumPy 1.26 không hỗ trợ Python 3.13.
   Colab: Runtime → Change runtime type → Runtime Version **2026.07** hoặc **2026.04**, chọn GPU.
   Cài SAM3 trong môi trường notebook riêng; không cài vào venv backend hiện hành.
2. Mặc định CHECKPOINT_SOURCE='public_mirror': tải từ
   [cubert-gmbh/sam3](https://huggingface.co/cubert-gmbh/sam3), không cần login/HF token.
   Đây là bản mirror weights SAM3 của Meta, không phải một model độc lập.
   Tải ẩn danh với revision đã pin và kiểm tra SHA-256 trước khi load model.
   Vẫn áp dụng SAM License được công bố trong repo mirror.
   Nếu chọn CHECKPOINT_SOURCE='meta', cần quyền tại
   [facebook/sam3](https://huggingface.co/facebook/sam3); token lấy từ môi trường/Colab Secret
   hoặc nhập bằng getpass. CHECKPOINT_PATH ưu tiên file SAM3 local nếu có.
   Không nhập token vào source.
3. Sửa cell config:
   - INPUT_DIR trỏ tới folder ảnh, hoặc IMAGE_PATHS liệt kê các ảnh.
   - UPLOAD_FROM_BROWSER=True để upload nhiều ảnh trên Colab.
   - VOCAB_MODE='predefined' để thử nhanh 13 class; sửa PREDEFINED_CLASSES tùy ý.
   - VOCAB_MODE='object' để dùng object.txt.
   - VOCAB_MODE='object-color' để dùng object-color.txt.
   - VOCAB_FILE chỉ định đường dẫn file tùy chỉnh; thiếu file sẽ báo lỗi.
   - CLASS_SUBSET chọn một nhóm noun, ví dụ ['person', 'car', 'cup']; mặc định không cắt class.
4. Run all. Nếu cell cài đặt yêu cầu restart: Runtime → Restart session;
   đặt INSTALL_DEPENDENCIES=False và INSTALL_TORCH=False, chạy lại từ cell config.
   Cell cài đặt kiểm tra numpy.random, Torch/torchvision và SAM3 trong process mới
   trước khi cho phép load model. Không tiếp tục cell import trong kernel vừa thay binary.
   Mỗi ảnh có overlay gốc/kết quả, bbox XYXY pixel, tên nhãn/score,
   mask PNG 0/255 cho từng instance, metadata JSON và summary.json.
   Output nằm trong sam3_output/<run_id>/; ảnh gốc không bị ghi đè.

Nếu không có file vocab ngoài, notebook dùng bản nhúng giống hai file đi kèm.
File ngoài được ưu tiên và không bị ghi đè. Có thể chỉ upload notebook để chạy.

### Lỗi `numpy.dtype size changed ... Expected 96 ... got 88`

Đây là lỗi ABI NumPy/C extension, có thể xảy ra khi pip thay NumPy trong lúc kernel
vẫn giữ module cũ. Dòng pkg_resources deprecated là cảnh báo riêng.
Bản notebook cũ ghi Python ≥3.12 quá rộng so với cap numpy<2 của revision SAM3 này.
Nếu traceback nằm dưới python3.13, hãy đổi sang runtime Python 3.12 mới trước,
không ép cài NumPy 1.26 trong Python 3.13. Cell mới pin NumPy và OpenCV tương thích,
cài lại NumPy bằng binary wheel và bắt buộc restart khi thư viện đã được nạp trước pip.

Nguồn: [NumPy ABI troubleshooting](https://numpy.org/doc/stable/user/troubleshooting-importerror.html),
[NumPy 1.26 hỗ trợ Python 3.9–3.12](https://numpy.org/doc/2.3/release/1.26.4-notes.html),
[Colab Runtime Version](https://research.google.com/colaboratory/runtime-version-faq.html).

### Lỗi weight trên CPU, input trên cuda:0

Builder SAM3 ở revision đã pin chỉ gọi model.cuda() khi device == 'cuda';
notebook cũ truyền 'cuda:0' nên model có thể còn trên CPU. Cell load model mới
load checkpoint trên CPU, gọi model.to(torch.device(DEVICE)).eval(), rồi kiểm tra
mọi named parameter/buffer trước khi tạo processor. Nếu đang giữ model cũ trong
kernel, chuyển bằng model.to(DEVICE).eval(), tạo lại Sam3Processor với cùng DEVICE,
rồi chạy lại cell xử lý ảnh. Không cần tải checkpoint hay cài môi trường lại.

### Lỗi `Got unsupported ScalarType BFloat16`

Autocast có thể trả bbox/score dạng torch.bfloat16 mà NumPy không chuyển trực tiếp được.
Hàm cpu_numpy mới detach/đưa tensor về CPU, đổi riêng bfloat16 sang float32 rồi gọi numpy().
Mask bool và ID integer giữ nguyên dtype; không đổi precision inference của model.
Nếu dùng notebook cũ, định nghĩa lại cpu_numpy rồi chạy lại cell xử lý ảnh.

## Rút gọn LVIS

Notebook gốc cell 2 tải LVIS_CATEGORIES của Detectron2 rồi lấy synonyms[0] cho 1.203 class.
Bản này gộp 1.058 category thành **617 object concepts**, bỏ 145 nhãn quá hẹp/mơ hồ;
thêm `paraglider` theo yêu cầu thành **618 object concepts** tổng cộng. Nhãn mới có action=added,
LVIS ID để trống trong bảng mapping;
giảm **48,6%** số noun cần thử. Đây là lựa chọn thủ công, chưa phải vocab tối ưu qua benchmark.

Ví dụ: bulldog/dalmatian/pug/puppy/shepherd dog → dog;
armchair/folding chair/rocking chair → chair; các kiểu mũ → hat;
water/beer/wine bottle → bottle. Giữ chair/bench/stool/sofa riêng,
car/bus/truck/bicycle riêng, fork/spoon/knife riêng vì hình dáng/công dụng khác biệt.
Các tên part/material mơ hồ, anatomical organ như heart, trang phục rất hiếm
và chi tiết chế biến thực phẩm được bỏ bớt. LVIS vốn chủ yếu là tên đồ vật,
không có nhiều tên khoa học Latin để loại; không xóa cả nhóm dụng cụ chỉ vì dùng trong khoa học.
`lvis_mapping.csv` giúp xem hoặc sửa quyết định cho từng ID; không sửa LVIS upstream.

## Các nhóm được giữ rõ tên

- Dụng cụ ăn uống: `spoon` (muỗng), `fork` (nĩa), `knife` (dao), `chopsticks` (đũa), `straw` (ống hút).
- Dụng cụ bếp: `ladle` (vá/muôi), `spatula` (xẻng nấu ăn), `tongs` (kẹp gắp), `whisk` (phới),
  `peeler`, `grater`, `strainer`, `funnel`, `rolling pin`, `cutting board`…
  Không gộp chúng thành một nhãn utensils. Soup/wooden spoon vẫn dùng nhãn phổ thông spoon.
- `paraglider`: dù lượn bay tự do, bổ sung ngoài LVIS; `parasail`: dù được kéo; `parachute`: dù nhảy.
- `playground slide`: cầu trượt, đã có sẵn.
- Trang sức/phụ kiện: `necklace` (vòng cổ), `bracelet` (vòng tay), `anklet` (vòng chân),
  `armband`, `ring`, `earring`, `brooch`, `bead`, `cufflink`, `gemstone`.
  Bỏ nhãn chung jewelry; không thay necklace/bracelet bằng jewelry.

## Chi phí và giới hạn

- Một image backbone pass cho mỗi ảnh, một grounding pass cho mỗi prompt.
  Full object-color có 7.416 prompt/ảnh; nó **không ít prompt hơn** 1.203 noun gốc.
- Mặc định COLOR_SEARCH='two_stage': quét noun → chỉ thử màu trên noun có hit.
  Bước proposal dùng ngưỡng 0.20, kết quả cuối mặc định 0.35. Noun bị miss ở bước đầu
  thì màu cũng bị bỏ qua; dùng 'exhaustive' nếu cần quét đầy đủ file màu.
- Base instance qua ngưỡng cuối nhưng không có color hit tương ứng được giữ nhãn noun,
  màu chưa biết; không tự gán màu bằng histogram.
- Chỉ gộp mask gần trùng trong cùng noun (mask IoU ≥0.90); giữ score cao nhất,
  ghi prompt cạnh tranh vào prompt_matches. Không dùng NMS giữa các object khác nhau.
- Color prompt có thể không đúng màu thực. Score không phải xác suất hiệu chuẩn.
  Màu overlay chỉ là màu hiển thị, không phải kết quả đo màu vật thể.
- Đã kiểm tra CPU/mock: đọc cả ba vocab mode, mapping, mask/bbox, duplicate handling,
  encode một lần/reset prompt, hai chế độ màu, export PNG/JSON và tránh trùng tên file.
  **Chưa chạy model/checkpoint thật trên GPU**, chưa đo recall/accuracy/tốc độ.

## Nguồn đã đối chiếu

- [LVIS categories / Detectron2](https://github.com/facebookresearch/detectron2/blob/247691a1c292654867deb35cabb27f18d75a1363/detectron2/data/datasets/lvis_v1_categories.py)
- [SAM3 README / cài đặt và API image](https://github.com/facebookresearch/sam3/blob/f1647e8d0c1d280991f4d1b7d974c2704537fe66/README.md)
- [SAM3 image processor / state, mask và bbox pixel](https://github.com/facebookresearch/sam3/blob/f1647e8d0c1d280991f4d1b7d974c2704537fe66/sam3/model/sam3_image_processor.py)

SAM3 source được pin tại `f1647e8d0c1d280991f4d1b7d974c2704537fe66`. Notebook dùng SAM3 image model,
không dùng YOLO và không cần tải Detectron2 để inference.

Public checkpoint pin: `cubert-gmbh/sam3` revision
`6d25af14a085ff9d3e1342c35bae7c87de4811f4`, file `sam3.pt` (3.450.062.241 byte),
SHA-256 `9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e`.
Metadata repo báo `gated=false`, request HEAD ẩn danh trả HTTP 200 khi kiểm tra.
Máy phát triển không tải cả checkpoint; notebook kiểm tra hash đầy đủ trên máy chạy inference.
Mirror công bố weights byte-identical với `facebook/sam3` revision
`3c879f39826c281e95690f02c7821c4de09afae7`; chưa tự đối chiếu file đầy đủ với upstream gated.
SAM3.1 chính thức vẫn gated; không dùng checkpoint video 3.1 thay vào builder image SAM3 này.
