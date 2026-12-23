# Độ gần nhau của từ có giúp chẩn đoán lỗi còn lại?

19/12/2026 · `research/photo-write-survival` trên `4922e206` · T4 · Ext‑1. [Kế hoạch](role_coherence-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_coherence.py) · [CPU](../../../experiments/ext1_pair_replay/role_coherence_report.py) · [Bảng](role_coherence.txt) · [Phân rã mất AP](refine_ambiguity.md).

Giữ nguyên z. Lấy hai từ khác nhau theo phân bố của cùng photo, đo trung bình tích vô hướng của hai vector text sau trừ tâm theo prior và chiếu vuông góc với ảnh, chia cho trung bình bình phương chuẩn. Ý tưởng xét mức gần nghĩa liên quan đến Kernel Language Entropy, không dùng entropy von Neumann. Phép đo không trực tiếp gán nghĩa hay phát hiện nền.

Ghép photo cùng lớp và cùng từ đầu theo log chuẩn. Còn 827 cặp ở 25 lớp sau ràng buộc chênh log chuẩn, khối lượng nhóm và xác suất cực đại đều ≤0,01. Bootstrap 5.000 lượt theo lớp photo, seed 42. Bên có độ gần cao hơn mất thêm 0,000875 [0,000187, 0,001396] điểm mAP trên 100 photo ở vai trò đúng. Với ảnh sai, chênh 0,000682 [−0,000754, 0,001778]. Ghép thêm xác suất trùng từ còn 800 cặp, cùng kết luận. Không dùng phép đo này làm cơ chế. Các hiệu là chênh chi phí của các ảnh được ghép sau đánh giá, không phải mức thay đổi mAP của một phương pháp.
