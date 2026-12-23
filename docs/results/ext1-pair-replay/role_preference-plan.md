# Khi đọc ra hai ảnh khác nhau, lỗi đến từ đảo thứ tự hay cùng chọn một ảnh?

18/12/2026 · research/patch-tangent-readout tại e04f01ef40504c31c564b8cfdf6853175ac83488 · Tesla T4 · Ext‑1 phát triển. Chẩn đoán sau khi tính điểm, không phải thuật toán. Dùng đủ 17.100 photo gồm trùng, không thay đổi RGB. Đã biết R cho tỷ lệ chọn ảnh nguồn cao hơn z. Chưa biết cấu trúc lỗi.

Với 123.750 cặp nguồn cùng lớp i,j, lấy độc lập một sketch của từng nguồn với xác suất đều. Mỗi sketch chọn giữa hai photo theo điểm từ CLIP, fixed-prefix, R, B1, W0, h, z. Tính kỳ vọng chính xác với hòa điểm cho nửa phiếu, giữ mọi bản vẽ. A là cả hai đúng, B là cùng chọn một ảnh, C là cả hai sai. Mất so với đúng tuyệt đối bằng B/2+C. Đo mức tăng của hai hạng khi đi R sang z và W0 sang z. Nếu chênh tổn thất B/2 lớn hơn chênh C qua CI95 mới coi ưu tiên cùng ảnh là nguồn chính của chênh lệch.

Để phân biệt một xu hướng chung ở mọi lớp và xu hướng riêng theo lớp, cho một sketch thuộc một trong 98 nguồn còn lại bỏ phiếu về cùng cặp. So với chọn nguồn từ 24 lớp khác. Cân đều nguồn và lớp, không dùng truy vấn đang xét. So xác suất lặp lại lựa chọn B, kèm đối chứng h cùng hướng với z. Không áp dụng phiếu cho retrieval. Bootstrap ghép cụm 25 lớp theo cặp nguồn, gallery cố định, 5.000 lượt seed 42. CI thăm dò. Báo AP toàn gallery theo evaluator gốc, đối chiếu kết quả đã lưu.
