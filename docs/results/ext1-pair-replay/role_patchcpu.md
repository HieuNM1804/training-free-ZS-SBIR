# Đổi cơ sở của 49 thông điệp patch trước MLP cuối

22/12/2026 · [Đăng ký](role_patchtest-plan.md) · [Chạy lại](role_patchcpu-plan.md) · [B1](../../../experiments/ext1_pair_replay/role_bpatchcpu.py) · [Z](../../../experiments/ext1_pair_replay/role_npatchcpu.py) · [Kiểm tra](../../../experiments/ext1_pair_replay/role_patchcpu_report.py) · [Số liệu CPU](role_patchcpu.txt) · [Lượt GPU](role_patchtest.txt).

**Loại hướng chọn một vị trí theo tiêu chí đã đăng ký.** 14.179 sketch Ext‑1 phát triển. Dùng 17.100 ảnh kể cả bản trùng, chia ngẫu nhiên 8.550 mỗi nửa, seed 42. AP của mỗi truy vấn tính riêng hai nửa rồi lấy trung bình, nhãn chỉ dùng sau chấm. Không coi hai nửa là hai tập độc lập. Tất cả ảnh trùng được giữ nguyên. P và O dùng nhãn một nửa để chọn cho nửa kia nên chỉ là phép đo chẩn đoán. P đọc 49 vị trí vật lý, O trộn 49 thông điệp bằng ma trận trực giao cố định giữ trung bình và hiệp phương sai trước MLP. Không gian sinh bởi các chênh lệch cũng giữ nguyên.

| Phép đo | B1 | Z |
|---|---:|---:|
| A gốc trên hai nửa |68,84|75,13|
| Vị trí có tổng attention lớn nhất |55,29|58,56|
| P chọn nhờ nhãn |84,18|88,11|
| O chọn nhờ nhãn |83,62|87,96|
| P−O, CI95 ghép 25 lớp 5.000 lượt |0,56 [−0,15, 1,35]|0,15 [−0,59, 0,93]|

Chênh P−O chưa phân biệt được với 0. O vẫn chứa thông tin riêng của từng ảnh. Chưa thể kết luận các hướng biến thiên có mang ngữ nghĩa hay chỉ tạo nhiều cơ hội chọn. Chưa kiểm tra khái quát. Cả hai tập vẫn dùng chung lớp.

Trên đủ gallery, CPU tái lập AP gốc sai số tối đa 0 ở B1 và 5,01e−6 ở Z. Cùng ma trận điểm Z, thay phép đo CPU bằng GPU lệch tối đa 0,002463, còn thay cách ghép lô đọc trên CPU lệch tối đa 0,000025. Trung bình P−O đổi dưới 0,001 điểm khi chạy lại. Dùng kết quả CPU.
