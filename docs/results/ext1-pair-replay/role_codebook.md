# Một tên có thể thay toàn bộ B1 không?

23/12/2026 · Ext‑1 phát triển · [Kế hoạch](role_codebook-plan.md) · [Độ nhạy](role_codesplits-plan.md) · [Mã](../../../experiments/ext1_pair_replay/role_codebook_report.py) · [Mã chia nguồn](../../../experiments/ext1_pair_replay/role_codesplits_report.py) · [Bảng](role_codebook.txt) · [Lặp 50 lần](role_codesplits.txt).

Dùng lại bảng AP 601 tên của B1, giữ nguyên thứ hạng của từng tên. Nếu biết nhãn để chọn tên hay hơn giữa hai tên đầu riêng từng truy vấn, mAP tối đa 65,670, so với 68,803 khi dùng đủ phân bố. Chọn chung một tên cho mỗi cặp có thứ tự chỉ đạt 64,970. Kết luận này chỉ áp dụng cho chọn đúng một trong hai tên trên đầu đọc photo cố định.

Khi được chọn bất kỳ tên nào trong 601 theo từng cặp, cận trên mẫu lên 84,120. Nhưng khi xác định ánh xạ bằng nửa nguồn khác và dùng tên đầu nếu chưa thấy cặp, trung vị 69,320, thấp hơn ánh xạ theo một tên 70,420 ở cả 50 lượt. Trong phần có hỗ trợ, chênh lệch trung vị +2,152. Phần thiếu hỗ trợ có mức −14,662, phụ thuộc quy tắc dự phòng. Toàn bộ phép tính này dùng nhãn gallery, chỉ để chẩn đoán. Không triển khai ánh xạ.
