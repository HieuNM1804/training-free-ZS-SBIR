# Tách attention khỏi chuẩn thông điệp trong hướng chung

18/12/2026 · research/patch-head-dependence · e04f01ef · T4 dự kiến · Sketchy Ext‑1 phát triển. Phép tách tiếp theo của [role_headspan](role_headspan.md). CLIP B/32 khóa, RGB gốc, đủ bản trùng, không học, chỉ thay một projector trong L₁. Mọi vector trích từng ảnh. Cùng A+B+G, U, D, evaluator. Đánh giá sau tính điểm.

Gọi mᵢ là thông điệp patch, sᵢ là tổng attention 12 head, bᵢ=mᵢ/sᵢ. H trừ trung bình theo vị trí. Hướng chung gốc là H(s/√‖m‖) = H(√s /√‖b‖). Vì ‖m‖ chứa s, không thể coi H(1/√‖m‖) là đối chứng hoàn toàn không có attention. So ba projector hạng một trên H√s (route), H(1/√‖b‖) (content, còn phụ thuộc tỷ lệ head trong patch), và H(1/√‖m‖) (den, kiểm tra lối giải thích chỉ cần mẫu số). Giữ chuẩn gốc cho U, D. Báo cos² với hướng chung, cả hai miền.

Giả thuyết ưu thế route chỉ được giữ khi route hơn cả content và den về mAP qua CI95 đồng thời, hơn A+B+G qua CI trên mAP và thắng nguồn. Kiểm tra content đối xứng. Nếu không, phân tích lỗi theo cặp. 25 lớp ghép 5.000 lần seed 42. Không chọn module khi không vượt R và CR qua CI hoặc dưới 71,39. Đây là phép chẩn đoán có điều kiện trên U,D, không chứng minh nhân quả của toàn mạng. Không đọc tập khác.
