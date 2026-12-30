# P1060 · So sánh CLS, NP và FP trên ba backbone OpenAI CLIP

FP trên ViT-L/14 đạt 87,39 ở Sketchy Ext‑1, 85,04 ở Ext‑2 và 80,31 ở TU‑Berlin. Ext‑1 và TU dùng mAP@all, Ext‑2 dùng mAP@200. Mức tăng tính bằng điểm phần trăm từ số chưa làm tròn.

| Backbone | Tập | CLS | NP | FP | NP − CLS | FP − CLS | FP − NP |
|---|---|---:|---:|---:|---:|---:|---:|
| B/32 | Ext‑1 | 30,16 | 63,74 | 69,16 | +33,58 | +39,00 | +5,42 |
| B/32 | Ext‑2 | 36,18 | 62,15 | 64,69 | +25,98 | +28,52 | +2,54 |
| B/32 | TU | 29,09 | 60,27 | 65,64 | +31,18 | +36,55 | +5,37 |
| B/16 | Ext‑1 | 36,54 | 73,27 | 76,01 | +36,73 | +39,47 | +2,74 |
| B/16 | Ext‑2 | 48,11 | 69,90 | 70,03 | +21,79 | +21,91 | +0,13 |
| B/16 | TU | 34,64 | 66,50 | 70,61 | +31,86 | +35,98 | +4,11 |
| L/14 | Ext‑1 | 46,69 | 83,16 | 87,39 | +36,47 | +40,70 | +4,23 |
| L/14 | Ext‑2 | 66,29 | 85,00 | 85,04 | +18,71 | +18,75 | +0,04 |
| L/14 | TU | 45,03 | 74,72 | 80,31 | +29,69 | +35,28 | +5,59 |

## Phần tăng do query cố định

NP dùng query CLS đã tiếp nhận thông tin từ ảnh. FP dùng CLS ban đầu để tạo query cố định theo head. Cả hai đọc cùng patch ở block cuối, dùng K và V phụ thuộc ảnh. Chênh lệch FP − NP đo riêng thay đổi query. Chênh lệch NP − CLS bao gồm nhiều thay đổi ở đầu ra.

Trên TU, FP hơn NP ở 26/30 lớp với B/32, 24/30 với B/16 và 23/30 với L/14. Khoảng tin cậy 95% cho mức tăng mAP@all lần lượt là [3,37 đến 7,46], [1,89 đến 6,70] và [3,17 đến 8,26]. Nếu chỉ tính mAP@200 trên TU, mức tăng là 2,13, 0,38 và 1,09. Hai khoảng tin cậy cuối chứa 0. Mỗi phép so sánh dùng bootstrap ghép cặp theo lớp 10.000 lần với seed 42.

## Giao thức và kiểm tra

Mã tập 1, 2, 3 tương ứng với Ext‑1, Ext‑2 và TU‑Berlin. TU có 2.130 sketch, 27.262 photo, 30 lớp. Cấu hình cố định, mỗi ảnh RGB được resize bilinear 224 × 224 và mã hóa độc lập, so cosine. Giữ ảnh trùng. Không dùng text, augmentation, ảnh seen hay hiệu chỉnh theo gallery. TU đã từng được đánh giá trong dự án. Lần này chỉ kiểm tra khả năng chuyển giao, không chọn cấu hình trên TU.

Chạy `python report.py` từ P1060 với hai thư mục cùng cấp P1058, P1059 và [V114/full1](https://github.com/HieuNM1804/training-free-ZS-SBIR-visual2-evidence/tree/d7fca4a/ket-qua/visual-2/V114/full1) tại `../../visual-2/V114/full1`. Bốn trường hợp thay đổi thứ tự khi bằng điểm đều giữ nguyên các metric. B/32 trên Sketchy khớp V114 từng truy vấn với CLS và FP theo metric chính.

[Điểm](scores.csv) · [Chênh lệch](contrasts.csv) · [Kiểm tra](checks.csv) · [Đồng điểm](ties.csv) · [Tái lập](replication.csv) · [Mã đã chạy](tu1060a.tgz)
