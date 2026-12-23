# Lỗi gắn với sketch, photo hay tương tác?

22/12/2026 · [Đăng ký](role_lossfield-plan.md) · [GPU B1](../../../experiments/ext1_pair_replay/role_blossfield.py) · [GPU Z](../../../experiments/ext1_pair_replay/role_nlossfield.py) · [Kiểm tra](../../../experiments/ext1_pair_replay/role_lossfield_report.py) · [Kết quả](role_lossfield.txt).

Trên Ext‑1 phát triển, với mỗi lớp lập bảng 1−k/r của từng sketch và từng photo đúng, k là thứ tự trong nhóm đúng, r là thứ hạng thật. Tách phương sai nội lớp của bảng theo hai hiệu ứng chính và tương tác. Giữ nguyên mọi ảnh. Bootstrap ghép lớp 5.000 lượt seed 42. Các tỷ lệ không phải điểm AP có thể lấy lại.

| Hệ | Sketch | Photo | Tương tác | Phần của phương sai sketch còn lại trong cùng nguồn |
|---|---:|---:|---:|---:|
| B1 |84,64%|7,27%|8,10%|60,93%|
| Z |78,74%|11,91%|9,35%|60,49%|

Hiệu ứng sketch tương quan 0,895 và 0,896 giữa B1 và Z khi tính trên hai nửa photo khác nhau sau xếp hạng toàn bộ. Hiệu ứng photo tương quan 0,797 và 0,809 khi chia sketch theo nguồn. Hậu kiểm bổ sung sau khi trừ trung bình từng nguồn cho tương quan 0,869 [0,823, 0,908] giữa độ khó sketch của hai hệ. Một sketch không có bản vẽ thứ hai, chỉ vắng ở phép so với bản cùng nguồn khác. Các nửa dùng chung thứ hạng và mẫu số. Không xem đây là phép lặp độc lập. Biến thiên theo sketch có thể bao gồm độ mơ hồ nội tại và cả lỗi của encoder.
