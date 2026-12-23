# Hiệu chuẩn riêng hướng của từng tên qua phép chiếu ViT

23/12/2026 · `research/visual-direction-calibration` từ `4922e206`, Kaggle T4 × 2. Ext‑1 phát triển. [Phân tích trước](role_visvar.md) bác bỏ phép khử độ nhạy tổng. Sau tách bán kính, dự báo giá trị AP chuyển dấu trên Z. Kiểm tra hậu nghiệm này chỉ là động cơ. Không có giả định độ lớn này dự báo trực tiếp điểm thu được.

Dùng [CLIP, ICML 2021](https://proceedings.mlr.press/v139/radford21a.html) và nguyên lý hiệu chuẩn thiên lệch từng đáp án từ phân bố tham chiếu của [Zhao và cộng sự, ICML 2021](https://proceedings.mlr.press/v139/zhao21c.html). Thay xác suất prompt rỗng bằng độ khuếch đại hướng trong không gian CLS đã chuẩn hóa LayerNorm. Đây là hiệu chuẩn phương sai có điều kiện trên hướng, không phải bản tái lập contextual calibration gốc. Chưa tuyên bố mới.

Với wᵢ là vector bộ phân loại trừ trung bình tên của một miền, L = H diag(γ) P, lấy sᵢ = ‖Lwᵢ‖/‖wᵢ‖. Chia logit đã trừ tâm theo tên cho s, trừ tâm lại và khôi phục chuẩn logit ban đầu cho mỗi ảnh. Softmax, phép giải mã và phép chấm điểm giữ nguyên. Nếu phép chiếu đẳng cự thì đầu đọc không đổi. Chính sách này bảo toàn phương sai tổng theo từng ảnh và độ dài hướng text. B1 dùng đúng 601 tên với biến đổi gốc, chỉ có sketch dùng logit. W₀ và Z tính độc lập cả hai phía. Không chỉnh nhiệt độ, không dùng ảnh tham chiếu.

Đối chứng hoán vị địa chỉ s cùng seed 42, và đối chứng dùng chuẩn chung s₀ = ‖Lwᵢ‖ để tách vai trò của bán kính. Giữ khi B1 tăng ít nhất 4 hoặc Z tăng 1,5 mAP và CI95 dương so với gốc và hoán vị. W₀ kiểm tra cơ chế. Đo mAP và P@100 toàn bộ 14.179 truy vấn trên 17.100 ảnh nguyên vẹn. Bootstrap 5.000 theo lớp. Nếu không đạt loại ngay.
