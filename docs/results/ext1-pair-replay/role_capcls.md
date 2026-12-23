# Attention cuối và hướng ban đầu của CLS

23/12/2026 · Ext‑1 phát triển · 14.179 sketch, 17.100 photo kể cả trùng · `research/patch-confirmation-constraint` từ `4922e206` · Kaggle 2 T4 · [Thiết kế](role_capcls-plan.md) · [Mã](../../../experiments/ext1_pair_replay/role_bcapcls.py) · [Bảng](role_capcls.txt) · [Kiểm tra](../../../experiments/ext1_pair_replay/role_capcls_report.py).

**Loại.** Khi dùng hướng CLS trước attention để đo thông điệp củng cố, 33,70% cặp sketch và head có kỳ vọng lớn hơn đọc đều 49 patch. Chiếu nhóm đó về mức đọc đều với độ lệch KL nhỏ nhất chuyển trung bình 2,20% khối lượng attention trên toàn bộ head. Các dòng đối chứng đảo dấu và hoán vị lần lượt chuyển 5,14% và 1,36%. Do độ can thiệp khác nhau, khoảng cách với hai đối chứng chưa cô lập được tác dụng riêng của hướng.

| Đầu đọc | Gốc | Giới hạn | Đảo dấu | Hoán vị | Chênh với gốc, CI95 theo lớp | Lớp tăng |
|---|---:|---:|---:|---:|---:|---:|
| B1 |68,803|68,571|67,225|68,729|−0,231 [−0,504, −0,005]|9/25|
| Z |75,101|74,820|73,823|75,036|−0,281 [−0,679, −0,004]|8/25|

Đối chứng CLIP khớp từng AP và P@100. Sai số lớn nhất khi dựng lại residual 1,91e−6 và sai số bảo toàn khối lượng attention 1,07e−7. Hai GPU cho cùng thống kê trong dung sai 1e−6. Bootstrap ghép theo 25 lớp 5.000 lần seed 42, CI danh nghĩa. Không đo TU hay Ext‑2. Phép đo hướng trước attention có thể bỏ sót các chiều khác mà MLP dùng. Kết quả bác bỏ cách can thiệp này, chưa loại trừ mọi dạng tự củng cố. Không thêm module hay tham số.

[Cận hậu nghiệm](role_capbound.txt) dùng AP thật để chọn giữa gốc và ràng buộc. [Mã](../../../experiments/ext1_pair_replay/role_capbound_report.py). Chỉ là giới hạn của quyết định bật hoặc tắt sau khi đã có cả hai vector. Không áp dụng cho các cách đổi vector khác hay cho phép nội suy. Không lấy nhãn để truy hồi.
