# Dự báo bằng thứ tự sau khi trừ ba vị trí

[Kế hoạch](held_order-plan.md) · [CPU](../../../experiments/ext1_pair_replay/held_order_report.py) · [Kết quả](held_order.txt) · [Dữ liệu](self_pull.npz)

Ext‑1 phát triển, T4 và CPU, `research/held-out-patch-order`, gốc `e04f01ef40504c31c564b8cfdf6853175ac83488`. 3.734 sketch khớp điều kiện. So 1.128 cặp mỗi ô, ưu tiên ô khớp thứ tự sau khi trừ ba vị trí giảm chi phí lỗi mới 0,989 điểm [0,572, 1,495]. So đối chứng dùng F là −0,330 [−0,609, −0,074] và so góc là +0,671 [0,139, 1,296]. Chọn cực đại toàn tập chỉ đạt 61,788. Bootstrap 5.000 theo 25 lớp seed 42. Dừng giả thuyết vì dưới ngưỡng và kém F ở phép so ghép. Chỉ chẩn đoán.
