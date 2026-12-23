# Từ cùng nguồn có ích ngay cả khi cân bằng lượng xác suất bị đổi

22/12/2026 · research/blind-relative-anchors · nền 4922e206 · Sketchy Ext‑1 phát triển · 2 Tesla T4 · [Thiết kế](role_exchangemass-plan.md) · [Đổi chỗ](role_exchangetop.md) · [Chọn theo độ tự tin](role_exchangeconf.txt) · [Mã GPU](../../../experiments/ext1_pair_replay/role_bexchangemass.py) · [CPU](../../../experiments/ext1_pair_replay/role_exchangemass_report.py) · [Kết quả](role_exchangemass.txt)

Chỉ chẩn đoán sau chấm. Biết trước hai sketch cùng một ảnh nguồn. Bản có xác suất cực đại lớn hơn cung cấp tên. Bản còn lại đổi chỗ hai trọng số để tên đó lên đầu. Đối chứng chọn tên khác có xác suất sát nhất trên cùng bản nhận. AP của bản cung cấp giữ nguyên. Đo chênh trung bình cả cặp, cân đều mỗi nguồn và bootstrap 25 lớp 5.000 lần seed 42. Dữ liệu có 35.852 cặp ở 2.499 nguồn. Mức tăng khi cho hai bản dùng chung từ đứng đầu do bản tự tin hơn quyết định đạt 1,885 điểm ở B1 và 1,886 điểm ở Z. Phép này cần biết ảnh nguồn, không đủ điều kiện cho một thuật toán xử lý từng ảnh.

| Hệ | Cặp có đổi | Cặp khớp dưới 5% | Nguồn khớp | Chuyển tên | Đối chứng | Hiệu trên cặp khớp và khoảng 95% |
|---|---:|---:|---:|---:|---:|---:|
| B1 |22.282|14.632 (65,67%)|1.847|+4,13|−1,09|+5,22 [4,01, 6,46]|
| Z |27.904|21.496 (77,04%)|2.280|+3,17|−0,45|+3,62 [2,67, 4,72]|

Độ lệch tương đối trung bình trong nhóm khớp là 0,88% và 0,64%. Các cặp ngoài nhóm có thể lệch lớn do mẫu số gần 0. Số liệu này không xác định hiệu ứng cho mọi cặp. Còn nhiễu do tần suất từ, nội dung và độ khó. Không dùng cặp cùng nguồn để chọn từ khi suy luận.

Hai lượt AP gốc và sau đổi khớp từng cặp. So với tệp trọng số trước, Z lệch tối đa 0,00000220 ở 35 sketch cuối. Hai lượt chia batch 64 và 512. Không đổi danh tính từ hay bản nhận. Khi bỏ riêng 73 cặp có sai khác khỏi phân tích độ nhạy, hiệu trên nhóm khớp là 3,63 [2,67, 4,72]. Giữ tất cả ảnh khi xếp hạng.
