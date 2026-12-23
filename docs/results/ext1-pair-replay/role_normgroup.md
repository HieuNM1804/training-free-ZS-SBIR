# Nguồn của hiệu ứng độ dài trên photo

19/12/2026 · `research/photo-write-survival` trên `4922e206` · T4 · chỉ Ext‑1. [Kế hoạch](role_normgroup-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_normgroup.py) · [CPU](../../../experiments/ext1_pair_replay/role_normgroup_report.py) · [Bảng](role_normgroup.txt). [Kế hoạch phân nhóm](role_normpartition-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_normpartition.py) · [CPU](../../../experiments/ext1_pair_replay/role_normpartition_report.py) · [Bảng](role_normpartition.txt).

Giữ nguyên hướng z, μ và trung bình log chuẩn photo từng lớp. Nhãn chỉ dùng chẩn đoán sau trích xuất. Với nhóm j có khối lượng posterior qⱼ, đặt Cⱼ = ∑ᵢ∈ⱼ (pᵢ/qⱼ)²/μᵢ. Chuẩn bình phương tỷ lệ với ∑ⱼ qⱼ² Cⱼ. Đo tác dụng của log tỷ số hai khối lượng và hai log C qua cả sáu thứ tự thêm. Khi một tọa độ vắng mặt dùng trung bình tọa độ trong lớp. Mỗi lần đều giữ nguyên trung bình log chuẩn của lớp.

| Nguồn thay đổi chuẩn | Δ mAP [CI95] | Qua ảnh sai | Qua ảnh đúng |
|---|---:|---:|---:|
| Phân bổ giữa hai nhóm |0,446 [0,361, 0,535]|0,484|−0,038|
| Tập trung trong 601 tên |1,498 [1,131, 1,883]|1,872|−0,374|
| Tập trung trong 32.520 từ |1,243 [0,978, 1,567]|1,341|−0,098|

**Bác bỏ giả thuyết phân bổ giữa nhóm chiếm ưu thế.** Chênh trong trừ giữa +2,294 [1,784, 2,891] mAP. Khi chia ngẫu nhiên lại, hiệu này vẫn dương ở 12/12 cách chia, bình quân +3,120 khi khớp số lượng và +2,106 khi xấp xỉ khối lượng prior. CI ghép trên 25 lớp, 5.000 lượt seed 42. Phần ảnh đúng và sai thay đổi nhẹ theo đường phân rã. Đây là hiệu ứng bên trong z khi giữ nguyên từ vựng và hướng. Không suy ra mức tăng so với B1 hay tính độc lập với tài nguyên từ vựng.
