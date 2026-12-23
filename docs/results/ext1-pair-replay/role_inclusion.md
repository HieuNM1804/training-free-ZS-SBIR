# Hai khái niệm trên một photo có giúp truy hồi không?

18/12/2026 · `research/photo-inclusion-probability` dựa trên `4922e206` · Ext‑1 phát triển · CLIP ViT‑B/32 đóng băng · 14.179 sketch và 17.100 photo kể cả bản trùng. Giữ nguyên RGB, từ, prior và hai prompt của [z](refine_measure.md). Tính mỗi ảnh độc lập. Không dùng nhãn khi mã hóa. [Kế hoạch](role_inclusion-plan.md) · [GPU](../../../experiments/ext1_pair_replay/role_inclusion.py) · [CPU](../../../experiments/ext1_pair_replay/role_inclusion_report.py) · [Dữ liệu](role_inclusion.npz) · [Bảng](role_inclusion.txt).

**Loại MVP.** Hai lựa chọn không hoàn lại ở phía photo làm giảm 0,575 điểm mAP@all [−0,942, −0,237] và 1,005 điểm mAP@200 [−1,474, −0,592]. Thắng z ở 7/25 lớp tại độ sâu đầy đủ, 3/25 lớp ở cả hai. Bootstrap ghép 25 lớp, 5.000 lần, seed 42.

| Cách đọc | mAP@all | mAP@200 phụ |
|---|---:|---:|
| z |78,014|81,106|
| Hai lựa chọn trên photo |77,439|80,100|
| Hai lựa chọn trên sketch |78,036|81,269|
| Photo khớp entropy |77,916|80,584|

Với posterior p, xác suất đọc được từ i nếu chọn đều một trong hai vị trí rút liên tiếp không hoàn lại là hᵢ = pᵢ(1 + ∑ⱼ≠ᵢ pⱼ/(1 − pⱼ))/2. Tính đóng bằng tổng chung, không lấy mẫu. Thay p bằng h trên photo trước phép chia căn prior của z. Mỗi ảnh tốn thêm chi phí tuyến tính theo số từ. Cách tính qua hai vị trí đã khớp với liệt kê trên 256 ví dụ nhỏ.

Áp dụng phân phối rút không hoàn lại của [Kool và cộng sự, ICML 2019](https://proceedings.mlr.press/v97/kool19a.html) cho mô tả photo và giữ kernel từ [Johnson và cộng sự, ICLR 2023](https://arxiv.org/abs/2210.01883). [RankCLIP](https://arxiv.org/abs/2404.09387) xét thông tin thứ hạng trong tiền huấn luyện. Ở đây kiểm tra phân phối lựa chọn trên CLIP đóng băng. Không tuyên bố mới về phân phối này.

Đối chứng khớp entropy trên từng ảnh có sai khác tối đa 2,01 × 10⁻⁶. MVP kém đối chứng này 0,477 [−0,679, −0,303] điểm. Không tăng số lựa chọn hoặc chọn đối chứng đảo chiều làm phương pháp.
