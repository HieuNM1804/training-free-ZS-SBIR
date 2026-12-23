# Đóng góp của attention cuối cho cả lớp đúng và đối thủ

22/12/2026 · `research/redraw-error-identity` · 4922e206 · hai T4 · [Thiết kế](role_idpath-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_bidpath.py) · [Đối chứng](../../../experiments/ext1_pair_replay/role_idpath_report.py) · [Bảng đủ](role_idpath.txt) · [Tổn thất theo ảnh](role_idloss.md)

**Bác dự báo.** So hai bản vẽ cùng nguồn, dùng cách phân rã tổng CLS theo từng lần ghi, giữ chính xác mẫu số chuẩn hóa ở đầu ra. Đo projection lên hướng chênh giữa hai tập đối thủ, cân theo tổn thất AP sau khi xếp hạng. Biên lớp đúng đo cosine với trung bình lớp đúng trừ trung bình 24 lớp còn lại. Trọng số từng nguồn bằng nhau, bootstrap theo cụm 25 lớp. Không chia riêng từng mẫu trước khi lấy trung bình.

| Đại lượng trong không gian ảnh | Tổng × 100 | Attention 12 × 100 | Tỷ lệ [CI95] |
|---|---:|---:|---:|
| Đối thủ B1 |1,100|0,571|51,92 [48,03, 55,79]|
| Đối thủ z một từ điển |1,154|0,575|49,84 [45,82, 53,80]|
| Biên lớp đúng |8,510|4,320|50,77 [41,43, 62,24]|
| Ảnh nguồn so với tâm lớp đúng |1,359|0,847| |

Chênh lệch tỷ lệ đối thủ và lớp đúng trong B1 bằng +1,16 [−13,08, 13,03] và z bằng −0,93 [−15,22, 11,09] điểm phần trăm. Không có căn cứ bỏ hoặc giảm toàn bộ attention cuối. Đây là phép đo trên cosine ảnh. Đối thủ được xác định bởi điểm của B1 và z nên có thiên lệch chọn mẫu. Không thể quy sai số retrieval cho một tầng từ phép đo này. Sai số tái lập vector dưới 1,77 × 10⁻⁷. Cần kiểm tra đường truyền cụ thể và kiểm soát khả năng lỗi chỉ do độ lớn của tín hiệu.
