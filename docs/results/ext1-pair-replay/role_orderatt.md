# Thứ tự từ từ bốn khối attention không đủ để thay thế cách đọc toàn từ điển

22/12/2026 · research/attention-ordinal-reassignment · 4922e206 · Sketchy Ext‑1 phát triển · [Thiết kế](role_orderatt-plan.md) · [Đối chứng từng cặp](role_exchangevote.md) · [GPU](../../../experiments/ext1_pair_replay/role_borderatt.py) · [CPU](../../../experiments/ext1_pair_replay/role_orderatt_report.py) · [Kết quả](role_orderatt.txt)

Thay thứ tự gán xác suất cho tên trong sketch bằng tổng hạng đóng góp attention ở bốn khối cuối. Mỗi ảnh độc lập, mỗi hệ một từ điển. Mọi giá trị xác suất được bảo toàn bằng phép hoán vị. Photo và evaluator giữ nguyên. Dùng 14.179 sketch và 17.100 photo gồm mọi bản trùng. Mốc gốc khớp chính xác cả bốn chỉ số ở từng truy vấn.

| Hệ | Gốc | Attention | MLP | Hiệu attention và CI bootstrap 25 lớp |
|---|---:|---:|---:|---:|
| B1 |68,80|40,88|6,12|−27,93 [−36,19, −19,71]|
| Z |75,10|27,94|6,27|−47,16 [−55,38, −38,43]|

Bác bỏ theo ngưỡng đã đăng ký. Hạng đầu thay đổi ở 98,31% sketch Z. Trung bình 69,12% khối lượng xác suất chuyển sang từ khác. Ngay cả 239 sketch giữ nguyên hạng đầu cũng giảm trung bình 33,92 điểm. Đây là nhóm được chọn sau can thiệp. Chẩn đoán cặp trước đó dùng ứng viên biết trước, khác cả cách tổng hợp thứ hạng lẫn tập ứng viên nên chưa cô lập nguyên nhân thất bại.

## Đối chứng sau thí nghiệm

[Phân tích theo tên](../../../experiments/ext1_pair_replay/role_exchangeprior_report.py) · [Bảng](role_exchangeprior.txt). Với Z, trên 18.019 cặp có cùng tên chuyển ở nhiều sketch nhận cùng nguồn, hiệu so với chọn ngẫu nhiên là 0,88 điểm. Thay phiếu bằng trung bình của bản nhận khác cùng nguồn và cùng tên chuyển vẫn đạt 0,72. Hiệu ghép còn 0,16 [0,07, 0,27]. Tên đối chứng có thể khác. Đây là chẩn đoán theo cặp có biết nguồn, không dùng để suy luận hoặc tuyên bố mức tăng. Trên B1, hiệu ghép là −0,001 [−0,126, 0,109].
