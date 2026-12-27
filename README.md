# FallFlow Multiview

FallFlow phát hiện ngã trong video RGB bằng YOLO11n, ByteTrack, optical flow và XGBoost. Mỗi luồng camera được xử lý độc lập. Xem [phân tích phương pháp](docs/ANALYSIS.md) và [kết quả tham chiếu](docs/results/metrics.csv).

| Thư mục | Nội dung |
|---|---|
| `fallflow/` | CLI, phát hiện người, theo dõi, đặc trưng, phân loại và cảnh báo |
| `models/` | Bốn mô hình XGBoost đã huấn luyện |
| `data/` | Hai video mẫu trong `videos/`, hộp YOLO trong `detections/`, nhãn và ma trận đặc trưng trong `inputs/` |
| `study/` | Chuẩn bị dữ liệu, đánh giá theo nhóm, TreeSHAP, kiểm tra ngưỡng và tạo dashboard |
| `demos/` | Dựng video so sánh từ dự đoán ngoài mẫu |
| `tests/` | Kiểm thử pipeline và tái lập kết quả |
| `docs/` | Phân tích và năm bảng tham chiếu |
| `runs/` | Đầu ra tạo khi chạy, Git bỏ qua thư mục này |

## Cài đặt

Chạy các lệnh từ thư mục gốc của repo với Python 3.12 trên Linux x86-64. Để dùng GPU, thay gói torch CPU bằng bản tương thích CUDA và thêm `--device 0` khi chạy detector.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m fallflow --help
```

## Chạy trên video mẫu

Bản phân phối đầy đủ có sẵn trọng số YOLO11n ở thư mục bên cạnh repo. Nếu chỉ có repo, thay đường dẫn sau bằng đường dẫn đến [yolo11n.pt](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt).

```bash
python -m fallflow infer data/videos/fall-11.avi --model models/global_flow --weights "../03 - Models/yolo11n.pt" --urfd --out runs/front
```

Mở `runs/front/preview.mp4` và `runs/front/events.jsonl`. Có thể thay video bằng `0` cho webcam hoặc URL RTSP. Thêm `--show` khi có màn hình. CLI mặc định dùng `rotation_invariant` nếu bỏ `--model`. Chỉ dùng `--coffee-mask` cho Coffee_room 320×240. Xem `python -m fallflow --help` để dùng manifest riêng.

## Kiểm thử và tái lập

Hai video mẫu và đặc trưng có sẵn đủ cho các lệnh dưới đây. Bộ kiểm thử đầy đủ huấn luyện lại trong thư mục tạm. Để kiểm tra nhanh, chạy `python -m unittest -v tests.test_study.PipelineTests tests.test_study.RotationTests`.

```bash
python -m unittest -v
python -m study.train --transfer
python -m study.report
python -m study.threshold_audit
```

Mở `runs/study/dashboard.html` bằng trình duyệt có JavaScript. Lệnh tạo dashboard cần kết quả `--transfer`. Nếu dùng `--out` cho lệnh huấn luyện, truyền cùng đường dẫn qua `--results` cho lệnh tạo dashboard. Kết quả kiểm tra ngưỡng ở `runs/threshold_audit/events.csv`.

Các mô hình trong `models/` đã học trên toàn bộ dữ liệu. Dashboard dùng dự đoán ngoài mẫu. CLI theo dõi mọi ID còn thí nghiệm chọn một người chính tại mỗi khung hình.

## Tùy chọn chạy từ RGB

Đọc điều khoản sử dụng bên dưới trước khi tải dữ liệu. Có thể đặt các AVI đã khôi phục từ bộ ZIP gốc vào `data/videos/` theo tên và SHA-256 trong `data/inputs/videos.csv`. Lệnh tải chỉ lấy video còn thiếu và kiểm tra mã băm. Chạy các lệnh sau nếu cần trích xuất lại từ đủ 72 video. Lệnh assemble ghi lại ba bảng windows, segments và coverage trong `data/inputs/`.

```bash
python -m study.download --accept-research-terms
python -m study.cache --weights "../03 - Models/yolo11n.pt"
python -m study.extract --force
python -m study.assemble
python -m study.train --transfer
python -m study.report
```

Lệnh cache chỉ xử lý video chưa có JSON tương ứng. Để dựng demo sau khi huấn luyện, cài FFmpeg và chạy các lệnh bên dưới. Nếu chỉ dựng demo, ngoài hai clip có sẵn, cần thêm fall-12, fall-12-cam1, le-C1, le-H38 và le-C63. Chỉ đọc các tệp .pk do chính bạn tạo.

```bash
python -m demos.replay
python -m demos.track
python -m demos.movie
```

## Video minh họa bằng tiếng Anh

Sau khi chạy `python -m study.train --transfer`, dùng FFmpeg và phông chữ Lato, DejaVu Sans Mono để dựng lại bốn video 30 giây cùng bản tổng hợp 12 chương. Các video phát chậm 0,5×, không có âm thanh. Mỗi cảnh hiển thị nhãn, dự đoán ngoài mẫu và cảnh báo của cả bốn mô hình.

```bash
python -m demos.english --videos data/videos --out runs/english
```

Tham số `--videos` trỏ đến thư mục AVI đã khôi phục. Cần 12 clip Le2i có tiền tố `le-` gồm C1, H38, C63, C10, H13, C14, H40, C41, H42, C69, H20 và H18. Để dựng riêng một video, thêm `--film` với giá trị `Overview`, `Falls`, `Daily-Activities` hoặc `Difficult-Cases`. Các lời bình dựa trên kết quả tham chiếu của thí nghiệm này.

## Phạm vi đánh giá

Đây là PoC nghiên cứu, chưa thích hợp làm hệ thống báo động độc lập. Phát hiện hành động ngã và giai đoạn ngay sau ngã. Chưa đánh giá dự báo trước va chạm. Mô hình `rotation_invariant` bổ sung đặc trưng bất biến khi xoay các điểm trên ảnh. Toàn bộ hệ thống vẫn phụ thuộc góc đặt camera.

## Kết quả chính

72 video, 5.353 cửa sổ nhân quả. Các clip chứa 28 lần ngã riêng biệt, trong đó 12 lần có hai góc. Các cột dưới đây là F1 sự kiện từ dự đoán ngoài mẫu gộp theo góc của 4 fold. Xem `docs/results/metrics.csv` để lấy số đếm và độ trễ.

| Mô hình | Số cột | Ngang · URFD | Xiên · Le2i | Trần · URFD |
|---|---:|---:|---:|---:|
| `geometry` · Hình học | 50 | **0,800** | 0,605 | 0,519 |
| `global_flow` · Thêm flow toàn thân | 126 | 0,688 | **0,769** | **0,643** |
| `regional_flow` · Thêm flow 3 vùng | 162 | 0,667 | 0,698 | 0,519 |
| `rotation_invariant` · Thêm đặc trưng bất biến | 198 | 0,688 | 0,732 | 0,593 |

`rotation_invariant` so với `regional_flow` tăng lần lượt 0,021 / 0,034 / 0,074. Khoảng bootstrap ghép cặp 95% theo nhóm đều chứa 0. Lấy lại mẫu 4.000 lần trên các dự đoán cố định, không huấn luyện lại từng lần. Khoảng này chưa phản ánh hết biến động khi huấn luyện lại. Với 8 người Le2i và 12 sự kiện trên trần, không thể khẳng định `rotation_invariant` tốt hơn `regional_flow` trong quần thể.

Trên Le2i, `global_flow` và `rotation_invariant` cùng phát hiện 15/16 lần ngã với 8 và 10 báo sai. Le-H18 mất track trong toàn bộ đoạn ngã, được tính FN kể cả khi không có cửa sổ. `global_flow` nhận nhầm 6/535 cửa sổ ngồi thành ngã, `rotation_invariant` nhầm 14/535. Cả hai nhầm 15/69 cửa sổ cúi thành ngã. Đây là số cửa sổ argmax, khác số sự kiện sau xác nhận.

Trong thử nghiệm chuyển góc chỉ học từ URFD ngang, `rotation_invariant` đạt F1 0,375 trên Le2i và 0,519 trên trần. Huấn luyện kết hợp đạt 0,732 và 0,593. Dữ liệu, người, ánh sáng, phòng và góc quay thay đổi cùng nhau. Không thể quy toàn bộ chênh lệch cho góc nhìn.

**Giới hạn góc trần** — Không có clip sinh hoạt âm độc lập. 76 cửa sổ normal trước ngã có track thuộc 4 clip. `global_flow`, `regional_flow` và `rotation_invariant` nhận nhầm cả 76 thành ngã. 39 cửa sổ sit chủ yếu là tư thế ngồi ban đầu, không có nhãn cúi. Chỉ báo cáo các cặp có dữ liệu. Không suy ra báo sai mỗi giờ. Thời điểm ngã được ước lượng từ camera ngang, đối chiếu hình ảnh theo frame. Hai camera không đồng bộ chính xác. Dịch đầu nhãn sớm hoặc muộn 200 ms làm F1 trần của `rotation_invariant` lần lượt thành 0,741 và 0,519. Cần thêm video sinh hoạt từ trần, nhãn độc lập, người và camera mới.

## Dữ liệu và chống rò rỉ

- URFD góc ngang gồm 12 clip ngã, 16 clip sinh hoạt. Góc trần là 12 cảnh ngã tương ứng. Hai camera của cùng sự kiện luôn ở cùng fold. URFD chưa có phân tách theo danh tính người. Nhãn được bổ sung thủ công trong data/inputs/urfd.csv. Cột split cũ không được dùng trong đánh giá 4 fold này.
- Le2i gồm 32 clip đã chọn từ Coffee_room_01/02 và Home_01/02, 16 ngã, 16 không ngã, 8 ID người theo OmniFall. Mỗi ID chỉ nằm ở một fold. Đây là nhóm camera cố định nhìn xiên, không có hiệu chuẩn góc cụ thể. Không đại diện cho toàn bộ Le2i.
- OmniFall 1 và 2 gộp thành fall, 3 và 4 thành sit, 5 và 6 thành lie. Các hoạt động khác và khoảng trống gán normal. Bổ sung bốn đoạn cúi kiểm tra bằng hình ảnh ở C10, C41, C63 và H20 trong data/inputs/bend.csv, frame đánh số từ 0, mốc cuối không tính. Nhãn cúi có thể chưa bao phủ các động tác cúi nhẹ. Dùng FPS thực tế của từng file. Xem data/inputs/segments.csv và data/inputs/coverage.csv.
- YOLO11n, imgsz 416, stride 3, ByteTrack, Shi–Tomasi, LK hai chiều. Duy trì track ngắn khi detector bỏ sót. Mỗi track phát mẫu xấp xỉ 10 Hz. Khi có nhiều mẫu cùng frame, chọn track có conf − 0,5 × age lớn nhất. Track giả và đổi ID vẫn có thể gây lỗi. Riêng Coffee_room dùng fallflow/filter_coffee.py để bỏ box lặp tại vị trí ghế trái. Đây là hiệu chỉnh dựa trên quan sát phòng đã biết, áp dụng cho cả 4 mô hình. Không mở cờ này ở các phòng khác. Hệ thống chưa được kiểm tra mù trên phòng mới.
- 4 fold dùng cùng lịch chia định trước, mỗi fold giữ 7 clip ngang, 8 góc xiên và 3 góc trần. Mỗi lần huấn luyện 3 fold, chỉ dự đoán fold còn lại. Mô hình chính trộn các góc trong tập huấn luyện, phân tích riêng từng góc khi kiểm tra. Phép thử transfer giữ nguyên fold, chỉ dùng train góc ngang. Cùng 100 boosting rounds, seed 42, ngưỡng 0,50 cho mọi cấu hình. Trọng số nghịch căn bậc hai của tích số cửa sổ trong đoạn và số đoạn của lớp. Khác giao thức của PoC cũ.
- Cảnh báo cần mẫu hiện tại đạt ngưỡng và ít nhất 2 trong 3 mẫu gần nhất đạt ngưỡng. Reset khi gián đoạn trên 450 ms. Mỗi lần báo ghép tối đa một sự kiện và phải bắt đầu trong khoảng nhãn. Báo sớm có thể tạo FP và FN. Trung vị độ trễ tính trên TP. Đo sự kiện theo từng video, không cộng hai góc URFD thành hai ca độc lập.

## Model `rotation_invariant` và SHAP

Với các điểm khớp p → q, đặt x = p − mean(p), y = q − mean(q), v = (q − p)/Δt, u = v − mean(v) và R = RMS độ dài x. Với ít hơn 6 điểm hoặc các điểm trùng nhau, trả về NaN. Mã nguồn ở fallflow/invariant.py.

| Tên | Công thức hoặc ý nghĩa |
|---|---|
| shape | (λ lớn − λ nhỏ) / tổng λ của ma trận yᵀy |
| dilation | Tổng tích vô hướng x·u chia tổng bình phương độ dài x |
| radial | Trung vị vận tốc hướng tâm có dấu, chia R, giới hạn mẫu số gần tâm |
| twist | Trị tuyệt đối tổng tích chéo 2D x và u chia tổng bình phương độ dài x |
| scatter | Tốc độ thay đổi tương đối của bán kính RMS |
| disorder | 1 trừ chuẩn trung bình vector đơn vị của các điểm đang chuyển động |
| drift | Tốc độ tâm đám điểm chia R |
| deform | RMS vận tốc sau khi trừ chuyển động chung, chia R |

Lấy mean và max của 8 đại lượng ở 0,5 và 2 giây. Thêm mức thay đổi shape và mức lắng chuyển động settling ở từng cửa sổ, tổng 36 cột. Settling so sánh 200 ms cuối với đỉnh trước đó. Bất biến được kiểm tra trên cùng tập điểm khớp khi xoay, tịnh tiến và đổi tỷ lệ chung. Khi đổi phối cảnh, detector, chọn điểm và che khuất đều có thể thay đổi. Mô hình cuối giữ lại toàn bộ đặc trưng của ba mô hình trước. So sánh này đánh giá cột đầu vào, không đo tốc độ phần cứng.

TreeSHAP chính xác qua pred_contribs cho từng lớp trong fold chưa học. Tổng các cột cộng bias khôi phục raw margin. Với cặp hành động, lấy hiệu SHAP theo logit, trung bình trị tuyệt đối trong từng clip rồi cân bằng hai lớp. Chỉ xuất cặp có đủ nhãn. SHAP mô tả mức mô hình dựa vào tín hiệu, không chứng minh quan hệ nhân quả.

- runs/study/shap.csv có xếp hạng và dấu trung bình. runs/study/local.csv lưu 6 cột nổi bật theo mẫu, bias và margin đầy đủ. Mỗi thư mục `runs/study/<tên_mô_hình>/` có `oof_shap.npz`, trục lần lượt là chỉ số sample, lớp và feature với bias ở cột cuối. Ghép với runs/study/scores.csv theo model và sample.
- runs/study/events.csv, confusion.csv, metrics.csv, uncertainty.csv và transfer.csv cho phép kiểm toán từng báo động. runs/study/features.csv ánh xạ nhóm cột. Các cột excluded không được đưa vào XGBoost.
- Trong Model `rotation_invariant`, energy_peak_2000 và iso_drift_max_2000 đứng đầu cặp ngã–ngồi ở cả ba góc. Với ngã–cúi, iso_deform_max_2000 đứng thứ 2 ở góc ngang và thứ 4 ở Le2i. Chỉ có 4 đoạn cúi Le2i, chưa đủ kết luận.

## Nguồn và quyền sử dụng

- [UR Fall Detection Dataset](https://fenix.ur.edu.pl/mkepski/ds/uf.html), Michal Kępski và Bogdan Kwolek. Video được chuyển mã, trích đặc trưng, bổ sung nhãn và đồ họa. Giữ [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) cho dữ liệu và bản phái sinh URFD, chỉ dùng nghiên cứu học thuật phi thương mại. B. Kwolek & M. Kępski, Human fall detection on embedded platform using depth maps and wireless accelerometer, Computer Methods and Programs in Biomedicine, 2014.
- [Le2i / ImViA](https://search-data.ubfc.fr/imvia/FR-13002091000019-2024-04-09_Fall-Detection-Dataset.html), [bản AVI trên Kaggle](https://www.kaggle.com/datasets/tuyenldvn/falldataset-imvia). I. Charfi và cộng sự, Optimized spatio-temporal descriptors for real-time fall detection, Journal of Electronic Imaging 22(4), 041106, 2013. Quyền video thuộc nguồn, bản Kaggle không ghi rõ giấy phép. Xác nhận điều kiện với chủ sở hữu trước khi tái phân phối hay thương mại hóa.
- [OmniFall](https://huggingface.co/datasets/simplexsigil2/omnifall), D. Schneider và cộng sự, [arXiv:2505.19889](https://arxiv.org/abs/2505.19889). Trích nhãn Le2i, gộp lớp và bổ sung nhãn thủ công như trên. Nhãn OmniFall theo [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
- YOLO11n và các thư viện có điều kiện riêng. Tham khảo [Ultralytics](https://www.ultralytics.com/license).
