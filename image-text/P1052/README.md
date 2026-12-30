# P1052 · Điều gì đưa P376 lên 76,44 và 75,32?

Đã tái lập 37 cấu hình trên Kaggle offline, ViT-B/32 đóng băng. Ext‑1 dùng 14.179 sketch thuộc 25 lớp và 17.100 photo, Ext‑2 dùng 12.694 sketch thuộc 21 lớp và 12.552 photo. Hai tập đều phục vụ phát triển. Không dùng ảnh seen, thông tin lớp khi truy hồi, thống kê gallery, lọc trùng, huấn luyện hay augmentation.

## So sánh cùng lần chạy

| Sketch / photo | Cosine ảnh Ext‑1 @all | Cosine ảnh Ext‑2 @200 | Dot qua từ Ext‑1 @all | Dot qua từ Ext‑2 @200 |
|---|---:|---:|---:|---:|
| N50 / N50, CLIP gốc | 30,161 | 36,176 | 73,414 | 72,803 |
| F49 / F49, DD | 59,186 | 63,045 | 76,251 | 74,527 |
| N49 / F49, P376 | 53,414 | 59,131 | 76,442 | 75,322 |

N giữ query CLS của block cuối, F dùng query sinh từ CLS đầu vào chưa có ngữ cảnh. 49 chỉ đọc key và value của patch, 50 bao gồm cả CLS. Giữ nhánh residual và MLP. Cả hai phía dùng một từ điển CLIP 32.875 token, câu `a drawing of a {token}.`, softmax trên toàn bộ từ với β = 90. Mỗi sketch chấm độc lập. Khi chuyển từ ảnh sang từ, giữ nguyên cách đọc ảnh.

P376 so với CLIP gốc tăng 46,281 / 39,146 điểm. Với dot qua từ đã bật sẵn, đổi cách đọc hai phía chỉ tăng 3,028 [1,327, 4,747] / 2,518 [−0,189, 5,637]. Với cosine ảnh, cùng thay đổi tăng 23,254 / 22,954. Tương tác bằng −20,225 [−23,714, −16,626] / −20,436 [−25,953, −14,802]. Không cộng mức tăng riêng rẽ. Kết quả này cho thấy hiệu ứng chồng lấn trên thang mAP, chưa xác định hai cách xử lý cùng một lỗi bên trong mạng.

Riêng thay query sketch từ F49 sang N49 khi photo là F49 làm cosine ảnh giảm 5,77 / 3,91. Với dot qua từ, mức tăng là 0,191 [−0,634, 1,067] / 0,795 [−0,673, 2,177]. Chưa đủ bằng chứng để xem query tự nhiên là đóng góp chính. Mốc 69,39 cũ khác giao thức, không dùng làm baseline của phép tách này.
## Tách phép tính trên cùng đặc trưng N49 / F49

| Điều kiện | Ext‑1 | Ext‑2 |
|---|---:|---:|
| Cosine hai vector logit qua từ | 23,771 | 38,244 |
| Cosine sau trừ trung bình logit từng ảnh | 50,123 | 63,573 |
| Cosine sau softmax | 70,868 | 68,163 |
| Dot sau softmax | 76,442 | 75,322 |
| Dot khi hoán vị từ ở một phía | 5,270 | 6,059 |

Cosine sau softmax so với trước softmax đã trừ trung bình tăng 20,745 [14,985, 26,402] / 4,590 [−0,816, 10,252]. Dot so với cosine sau softmax tăng 5,574 [3,535, 7,660] / 7,159 [4,064, 10,328]. Thắng 21/25 và 18/21 lớp. Với một sketch q, dot(q,p) = cos(q,p) × ‖q‖₂ × ‖p‖₂. Chỉ chuẩn photo thay đổi giữa ứng viên. Bình phương chuẩn là tổng bình phương các xác suất từ, lớn hơn khi phân bố tập trung. Điều này chưa chứng minh độ tập trung là độ tin cậy đã hiệu chuẩn.

| Hạng tên đúng phía sketch | Δ dot − cosine Ext‑1 | Ext‑2 |
|---|---:|---:|
| 1 | −1,076 | +0,086 |
| 2–32 | +3,986 | +5,332 |
| Sau 32 | +14,643 | +11,259 |
| Thiếu ánh xạ | +3,682 | +8,923 |

Hậu kiểm từ hạng P1028 sau truy hồi. Riêng 3.887 / 4.451 sketch có tên sau 32 đóng góp 4,014 / 3,948 điểm vào chênh lệch toàn tập. Nhóm khác nhau về lớp và độ khó. Không suy ra quan hệ nhân quả. Đối chứng top-1 trong CSV chỉ kiểm tra trùng từ, có rất nhiều đồng hạng. Không dùng làm baseline.

## Kiểm tra

Bootstrap ghép cụm lớp 10.000 lượt seed 42, giữ trọng số số sketch. Phân tích thăm dò. Đối chiếu P1028 sai số AP tối đa dưới 3×10⁻⁷. Khi thu nhỏ gallery ở kiểm tra Ext‑1, hai vị trí 191–192 của biến thể F50/F50 đổi chỗ, AP giữ nguyên. Thử trực tiếp thứ hạng thô so với biến đổi điểm KD trên 1.000 / 840 sketch làm chênh dot trừ cosine thay đổi dưới 0,0001 điểm. Phép thử chỉ ép double ở đầu vào TorchMetrics không đủ vì thư viện ép lại float32.

Chạy `python -B report.py`, `python -B diagnostics.py`, `python -B archive.py` từ đây với dữ liệu đã lưu. [Điểm](scores.csv) · [Hiệu ứng](effects.csv) · [Nhóm](groups.csv) · [Kiểm chứng](checks.json) · [Làm tròn](precision.json) · [Đối chứng cũ](archive_effects.csv).
