# Đo phần trùng lớp ngoài các photo mang từ dự báo

17/12/2026. Sketchy Ext‑1 phát triển, `research/shared-token-gain` nền e04f01ef40504c31c564b8cfdf6853175ac83488, Kaggle T4 khi có kết nối. Bước tiếp từ [cận theo chi phí của ảnh](rival_budget-plan.md). Giữ nguyên thứ tự evaluator, mọi bản trùng và toàn bộ chi phí trong mẫu số. Không dùng từ hoặc nhãn để tính điểm truy hồi.

Với từng cặp i,j trong [2.830 cặp đã khóa](rival_word-plan.md), p là phân phối lớp theo từ dự báo trước đây. Gọi C_i(a) là chi phí AP của ảnh sai a, chuẩn hóa theo tổng mất của truy vấn i. Đo 50 Σ_a (C_i(a)−C_j(a))(p_i(y_a)−p_j(y_a)). Tách tổng theo ảnh có từ đầu trùng một trong hai từ dự báo và ảnh còn lại. Giữ nguyên mọi điểm trước khi tách. Thu thập cả F và Gram. Đối chứng khi khớp AP cả hai đầu đọc, chênh tối đa 0,05 đã cố định.

Đếm lại mất AP theo lớp và so với gram_common.npz cho mọi truy vấn, sai số tối đa dưới 1e−7. Tổng hai phần phải khớp kết quả cũ, phần còn lại phải thỏa cận AP đã đo theo từng cặp. Mỗi nguồn một phiếu, bootstrap 5.000 lần seed 42 theo lớp. Nếu cận dưới 95% của phần còn lại dương ở Gram cả toàn mẫu và khi ghép AP, mới loại giải thích rằng chỉ các photo mang chính hai từ dự báo tạo hiệu ứng. Không gán nguyên nhân cho hình dạng hay nền. Đây là phép phân rã sau xếp hạng, không tính lại AP khi thay gallery.
