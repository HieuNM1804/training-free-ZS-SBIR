# P1057 · Fixed-prefix trên DINOv2 ViT-B/14

Toàn bộ Sketchy Ext‑1 có 14.179 sketch và 17.100 photo, Ext‑2 có 12.694 sketch và 12.552 photo. Giữ mọi bản trùng. Cùng một cách đọc ở cả hai phía. Không dùng TU, text, augmentation, huấn luyện hoặc xếp hạng lại.

|Cách đọc|Ext‑1 mAP@all|Ext‑2 mAP@200|
|---|---:|---:|
|CLS gốc|51,89|43,80|
|FP, query cố định|8,67|12,65|
|NP, query theo ảnh|31,32|40,43|
|FP giữ LayerScale|14,46|17,33|
|NP giữ LayerScale|60,05|57,99|

FP dùng CLS ban đầu cộng vị trí làm đầu vào chuẩn hóa và phép chiếu Q của block 12. NP dùng CLS đã qua 11 block. Hai cách cùng đọc K,V của 256 patch từ ảnh RGB 224 × 224, bỏ các bias K,V,O, bỏ residual và MLP cuối, trừ trung bình kênh và nhân gain của LayerNorm cuối. Bản LS giữ hệ số LayerScale học sẵn sau phép chiếu O, trước khi trừ trung bình. L2 và cosine trong 768 chiều.

FP kém CLS ở mọi lớp trên cả hai split. Khi giữ LS, đổi từ FP sang NP tăng 45,59 / 40,66 điểm. NP-LS vượt CLS 8,17 [3,30 đến 13,87] và 14,19 [9,09 đến 19,89] điểm, thắng 18/25 và 18/21 lớp. CI95 bootstrap theo lớp 10.000 lượt seed 42. Đây là kết quả đối chứng, chưa có bằng chứng về cơ chế tiền huấn luyện gây ra khác biệt với CLIP.

[Thiết kế](plan.md) · [Mã](image/experiments/one_sketch/worker.py) · [Điểm](scores.csv) · [Chênh lệch](differences.csv) · [Theo lớp](classes.csv)

Dùng checkpoint v2b và mã DINOv2 theo [P1056](../P1056/README.md), chạy cùng lệnh trong thư mục P1057. Chạy `python -B report.py` để kiểm tra hai ZIP và đối chiếu CLS với P1056. Bốn metric khớp từng truy vấn. 45 kiểm tra mỗi split có sai số điểm bằng 0. Ba lần đổi vị trí đồng điểm ngoài top 200 không đổi metric. Xem [kiểm tra](checks.csv) và [đồng điểm](ties.csv).
