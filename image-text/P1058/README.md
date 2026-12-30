# P1058 · Fixed-prefix trên OpenAI CLIP ViT-B/16

Cả hai phía dùng 196 patch, RGB 224 × 224 và cosine. Chấm đủ 14.179 sketch × 17.100 photo trên Ext‑1, 12.694 × 12.552 trên Ext‑2. Giữ mọi ảnh trùng. Không dùng text, augmentation, dữ liệu seen hoặc TU. Cả hai split dùng để phát triển.

|Đầu ra|Ext‑1 mAP@all|Ext‑2 mAP@200|
|---|---:|---:|
|CLS gốc|36,54|48,11|
|AR, query theo ảnh và giữ residual cùng MLP|45,37|56,67|
|FAR, query cố định và giữ residual cùng MLP|48,49|56,27|
|NP, chỉ đọc patch với query theo ảnh|73,27|69,90|
|FP, chỉ đọc patch với query cố định|76,01|70,03|

FP hơn CLS 39,47 / 21,91 điểm. Riêng tác dụng của query cố định khi cùng đọc patch là +2,74 [0,65 đến 5,29] và +0,13 [−1,86 đến 2,79]. CI95 bootstrap ghép cụm lớp 10.000 lần, seed 42. Hậu kiểm AP@200 trên cả hai split cho +0,06 và +0,13, cả hai CI đều chứa 0. Không quy toàn bộ mức tăng cho query cố định. FP trên B/16 hơn FP trên B/32 của V114 6,85 / 5,33 điểm. Hai checkpoint khác nhau nên chưa thể quy chênh lệch cho số patch.

[Thiết kế](plan.md) · [Mã](image/experiments/one_sketch/worker.py) · [Điểm](scores.csv) · [Chênh lệch](differences.csv) · [Theo lớp](classes.csv) · [Cùng độ sâu](cutoff.csv)

45 kiểm tra mỗi split có sai số điểm bằng 0. Trên Ext‑2, hai lần thay thứ tự gallery đổi vị trí đồng điểm, giữ thành viên top 200 và cả bốn metric. Xem [kiểm tra](checks.csv) và [đồng điểm](ties.csv).

Tái lập trên Kaggle với dữ liệu Sketchy như V114. Chạy `download.py` tại `/kaggle/working/clip1058`. Từ thư mục mới chứa `image`, chạy `CUDA_VISIBLE_DEVICES=0 python -Bu image/run.py 1` và `CUDA_VISIBLE_DEVICES=1 python -Bu image/run.py 2`. Đối chiếu hai ZIP với `python report.py` và `python cutoff.py` khi có `../../visual-2/V114/full1` đã giải nén từ [visual-2](https://github.com/HieuNM1804/training-free-ZS-SBIR-visual2-evidence/tree/d7fca4a/ket-qua/visual-2/V114).
