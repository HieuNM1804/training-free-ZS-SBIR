# Bỏ phần attention mà mọi truy vấn cùng nhận

[Kế hoạch và nguồn](receiver-plan.md) · [Mã](../../../experiments/ext1_pair_replay/receiver.py) · [GPU](receiver.npz) · [Kiểm tra](../../../experiments/ext1_pair_replay/receiver_report.py) · [Kết quả](receiver.txt)

17/12/2026, `research/receiver-intersection`, nền `e04f01ef40504c31c564b8cfdf6853175ac83488`, Kaggle Tesla T4. Chỉ Sketchy Ext‑1 phát triển. Không thay photo. Với mỗi head, trừ khỏi phân bố fixed-prefix phần giao cực đại của phân bố đó và 49 hàng patch của cùng ảnh. Đối chứng trừ cùng khối lượng theo tỷ lệ của từng vị trí trong fixed-prefix.

| Đầu đọc sketch | mAP | P@100 |
|---|---:|---:|
| F |69,159|76,854|
| Trừ theo tỷ lệ |69,272|76,831|
| Trừ giao |69,912|77,307|

Mất trung bình 29,84% attention mỗi head. So với F tăng 0,753 [0,386, 1,136], với đối chứng cùng lượng tăng 0,640 [0,306, 1,007]. Năng lượng tâm điểm trên gallery giảm 10,55%, phương sai giữa lớp tăng 4,19%. Chưa xác định phần giảm có phải cơ chế gây tăng AP. So mốc lịch sử chỉ +0,523 [−2,354, 3,659]. **Loại theo ngưỡng 71,39**, không chỉnh liều trừ. Khoảng 95% ghép theo 25 lớp truy vấn, 5.000 mẫu, seed 42, gallery cố định.
