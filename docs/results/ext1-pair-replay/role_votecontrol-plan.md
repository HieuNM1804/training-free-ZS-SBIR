# Kiểm tra cách bỏ phiếu trên đúng cặp ứng viên

22/12/2026 · research/attention-ordinal-reassignment · 4922e206 · Ext‑1 phát triển. Hậu kiểm sau [MVP thất bại](role_orderatt.md). Giữ bốn lần ghi attention cuối, đo (i) đa số trên từng cặp, (ii) thứ tự hai ứng viên theo tổng hạng toàn từ điển, hòa theo logit như MVP, (iii) logit cuối. Mỗi cách chỉ chọn giữa cùng hai phương án. Không chỉnh cách xếp hạng photo.

1. Giữ nguyên đúng cặp có thông tin nguồn và mức dịch chuyển khớp trong 5% của [đối chứng trước](role_exchangemass.md). Lấy AP đã chấm khi đưa từng ứng viên lên đầu. Nếu tổng hạng toàn từ điển còn dự báo tốt trên đúng cặp này, thay cách tổng hợp không đủ để giải thích thất bại.
2. Giữ cùng bản nhận, tự chọn hai từ đứng đầu từ chính sketch. Giữ nguyên hoặc hoán đổi vị trí 1 và 2. Dùng AP đã chấm ở [đổi hạng](role_exchangetop.md). Chấm cả tập 14.179 bằng đối chứng nguồn cũ nếu khả dụng, báo rõ số truy vấn. Phép này thay cả ứng viên lẫn khoảng xác suất và hành động. Không suy diễn rằng chỉ riêng cách sinh ứng viên gây ra chênh lệch.

Đo thay đổi AP so với logit và so với đa số, ghép theo lớp 5.000 lần seed 42. Đây là hậu kiểm, không làm MVP mới. Không dùng nhãn chấm làm tín hiệu suy luận.
