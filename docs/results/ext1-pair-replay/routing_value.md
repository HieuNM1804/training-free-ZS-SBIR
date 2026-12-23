# Phần value được xác định bởi attention

[Kế hoạch và nguồn](routing_value-plan.md) · [Mã T4](../../../experiments/ext1_pair_replay/routing_value.py) · [Dữ liệu](routing_value.npz) · [Kiểm tra CPU](../../../experiments/ext1_pair_replay/routing_value_report.py) · [Bootstrap](routing_value.txt)

Sketchy Ext‑1 phát triển. Kaggle Tesla T4, `research/routing-value-projection`, nền `e04f01ef40504c31c564b8cfdf6853175ac83488`. 14.179 sketch, 17.100 photo, đủ các bản trùng. Đầu đọc fixed-prefix F, cùng CLIP ViT-B/32 đóng băng. Mỗi ảnh mã hóa độc lập. Không dùng text, mẫu phụ, gradient hay dữ liệu seen trong descriptor.

Với mỗi ảnh, log attention trừ trung bình theo vị trí cho biết đúng 12 tọa độ tuyến tính của patch đã chuẩn hóa và trừ trung bình vị trí. B là ma trận của 12 bộ lọc có tính gain LayerNorm, đã trừ trung bình kênh. Dùng nghịch đảo giả để khôi phục hình chiếu trực giao lên không gian hàng B. Đưa phần chiếu qua value và các trọng số attention ban đầu, được N. Trừ N trước L2. Hạng B bằng 12. Cách làm này chỉ tách phần tuyến tính, chưa loại mọi phụ thuộc giữa key và value.

| Miền trừ N | mAP | P@100 | Δ so F [95%] | Chi phí nhóm photo gây nhầm |
|---|---:|---:|---:|---:|
| Không |69,159|76,854|0|6,550|
| Sketch |66,968|75,114|−2,191 [−3,224, −1,199]|7,967|
| Photo |69,548|77,112|+0,389 [−0,079, 0,845]|6,198|
| Cả hai |67,586|75,366|−1,573 [−2,342, −0,825]|7,516|

**Loại MVP.** Trên 309.197 cặp photo cùng lớp và cùng từ, cosine giữa F và N dự báo cờ từng đứng đầu sai với AUC 38,60% [32,62%, 44,88%], ngược dự đoán. Không đảo dấu để cứu. Tác động can thiệp photo trừ can thiệp sketch là +2,579 [1,207, 3,974]. Lợi ích mAP riêng ở photo chưa ổn định dù chi phí nhóm đã đánh dấu giảm 0,352 [0,269, 0,438] ở 25/25 lớp. Cờ chỉ dùng sau xếp hạng. Bootstrap ghép 25 lớp, 5.000 lần seed 42. [Đối chứng cùng góc](routing_mirror.md) kiểm tra sự phụ thuộc vào chiều dịch chuyển.
