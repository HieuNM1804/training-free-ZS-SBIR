# Tín hiệu của cùng một tên trong các patch có giúp tách những photo bị xếp lẫn?

18/12/2026 · research/word-conditional-patch-response từ e04f01ef40504c31c564b8cfdf6853175ac83488 · Kaggle T4 · Ext‑1 phát triển. Giữ nguyên RGB, toàn bộ bản trùng và CLIP. Chỉ phân tích, không sửa điểm z.

[Kết quả chọn cùng ảnh](role_concord.md) gợi ý một từ có thể làm nhiều truy vấn đồng ý dù ảnh đúng khác nhau. Dùng thông điệp m của 49 patch fixed-prefix đã kiểm chứng. Đặt uᵢ = mᵢ/‖mᵢ‖, bᵢ tỉ lệ với ‖mᵢ‖, C = Cov_b(u). Khi đổi xác suất patch thành bᵢ exp(ε uᵢᵀt) rồi chuẩn hóa, hạng tuyến tính của thay đổi trung bình là Ct. Tính trực tiếp, không chạy biến thể ảnh hay gradient. Với w là argmax z của sketch, t là embedding của w trừ trung bình theo prior, dùng vector đơn vị d = Ct/‖Ct‖. So hướng d theo cùng w ở hai miền. Đối chứng thay w bằng hoán vị chung trong từng nhóm từ, seed 42. Đối chứng thứ hai là hướng trung bình patch trước khi đổi xác suất.

1. So ảnh nguồn với 99 nguồn khác cùng lớp khi w góp hơn nửa cả hai tích z, tính riêng trên nhóm có cả hai bản vẽ cùng argmax và w chiếm hơn nửa cả bốn tích. Cân đều cặp nguồn như role_concord. Đo xác suất chọn ảnh riêng, cùng chọn, và tỷ lệ cả hai chọn đúng. 
2. Giữ mọi photo khi xếp hạng. Xét từng ảnh đúng giữa hai ảnh sai sát điểm z như role_boundary, yêu cầu w chiếm hơn nửa điểm cả ba, lấy trung bình theo query đủ điều kiện. Đo xác suất chọn ảnh đúng khi so với cả hai phía. Báo tỷ trọng chi phí AP bao phủ. Kiểm tra độc lập trên toàn bộ đảo hạng có cùng w bằng trọng số 1/(m r), m là số ảnh đúng, r là hạng ảnh đúng. 

Chỉ phát triển hướng này nếu ở cả hai mục d thắng 50% và vượt hoán vị qua CI95 bootstrap ghép theo lớp 5.000 lượt seed 42. Bỏ ngay nếu không đạt. So thêm với trung bình để phát hiện trùng tín hiệu. Chưa có bằng chứng mới về mAP từ các tỷ lệ này. Kế thừa phân rã theo patch của Gandelsman ICLR 2024 và ý tưởng pooling có điều kiện của FLAIR CVPR 2025. Kiểm tra cần tách được nội dung từ khỏi hướng thị giác nói chung.
