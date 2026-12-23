# Tách lựa chọn chung và phân biệt nguồn

[Kế hoạch](mass_vote-plan.md) · [T4](../../../experiments/ext1_pair_replay/mass_vote.py) · [Dữ liệu](mass_vote.npz) · [CPU](../../../experiments/ext1_pair_replay/mass_vote_report.py) · [Kết quả](mass_vote.txt)

17/12/2026, `research/conditional-patch-moment` nền `e04f01ef40504c31c564b8cfdf6853175ac83488`, Kaggle T4. Chỉ Ext‑1 phát triển. Dùng mọi thứ hạng gốc và [đối chứng B, C](mass_schur.md). Mỗi cặp nguồn i,j: phiếu +1 khi i đứng trước j, −1 khi j đứng trước. Trung bình phiếu của bản vẽ từ i là a, từ j là b. Đặt c=(a+b)/2 và d=(a−b)/2. Xác suất cùng chọn là (1+c²−d²)/2, xác suất chọn đúng là (1+d)/2. Đơn vị điểm phần trăm, 5.000 mẫu ghép 25 lớp, seed 42.

| Phân tích | Δ cùng chọn | Δc²/2 | −Δd²/2 |
|---|---:|---:|---:|
| 123.750 cặp | +1,664 | +1,368 [1,059, 1,738] | +0,296 [0,097, 0,505] |
| 123.651 cặp có hai bản vẽ trở lên mỗi nguồn, bỏ tự ghép | +1,664 | +1,495 [1,160, 1,903] | +0,169 [−0,039, 0,390] |

Thành phần chung lớn hơn ở cả hai cách tính. Sai lệch tự ghép triệt tiêu ở tổng, vẫn ảnh hưởng từng thành phần. Xác suất hai nguồn đều ưu tiên ảnh của mình hơn nhóm 98 nguồn ngoài cặp giảm 1,442 [0,816, 2,089]. Đây là kết quả về hành vi xếp hạng sau thay đổi moment. Không quy nguyên nhân cho đặc điểm pixel hay giải thích trực tiếp tỷ lệ mAP. Xem [đối chứng khác lớp](mass_agree.md).
