# Vị trí tốt nhất có lặp lại giữa các bản vẽ?

[Kế hoạch](index_transfer-plan.md) · [Nguồn số liệu T4](single_ray.npz) · [Mã CPU](../../../experiments/ext1_pair_replay/index_transfer_report.py) · [Kết quả](index_transfer.txt)

Ext‑1 phát triển, `research/ordinal-sketch-projection`, nền `e04f01ef40504c31c564b8cfdf6853175ac83488`. Một nguồn chỉ có một bản vẽ, nên 14.178 truy vấn có đối chứng vẽ lại. Giữ đủ 17.100 photo. Lấy trung bình AP qua từng lần chuyển chỉ số, không cộng điểm giữa các bản vẽ. Nhãn chỉ dùng chẩn đoán.

| Chỉ số lấy từ bản khác | Cùng nguồn | Khác nguồn cùng lớp | Khác lớp | Cùng nguồn trừ cùng lớp [95%] |
|---|---:|---:|---:|---:|
| Tọa độ patch |47,270|38,007|35,722|+9,263 [7,990, 10,622]|
| Độ dài tiền tố |67,392|66,814|65,387|+0,577 [0,401, 0,757]|

Hai cách chuyển cùng nguồn kém F lần lượt 21,891 và 1,770 điểm. Chênh giữa oracle riêng từng sketch và chuyển cùng nguồn là 36,218 và 9,433. Chưa kiểm soát hình học, dịch chuyển nét và biến đổi nội dung theo ngữ cảnh. Không suy ra vị trí là nguyên nhân duy nhất. Báo cáo bootstrap 5.000 lần theo 25 lớp, seed 42.
