# Một photo được ưu tiên theo lớp

[Thiết kế](mass_winner-plan.md) · [GPU](../../../experiments/ext1_pair_replay/mass_winner.py) · [Dữ liệu](mass_winner.npz) · [CPU](../../../experiments/ext1_pair_replay/mass_winner_report.py) · [Bảng đầy đủ](mass_winner.txt)

17/12/2026, `research/conditional-patch-moment`, nền `e04f01ef40504c31c564b8cfdf6853175ac83488`, T4. Chỉ Sketchy Ext‑1 phát triển. 14.179 sketch, 17.100 photo giữ bản trùng. So [hướng B và moment C](mass_schur.md) có căn có dấu, dùng hạng chính thức. Đối chiếu AP từng sketch và phân bố hai đầu theo lớp với các lần chạy độc lập của mã. 5.000 bootstrap ghép theo 25 lớp, seed 42. Nhãn chỉ dùng trong phân tích.

Trong [các cặp hai nguồn cùng lớp](mass_pairs.md), cân bằng theo cặp nguồn, 3,678% từ cả hai đúng chuyển sang cùng chọn một ảnh, 2,402% chuyển ngược. Chênh +1,276 điểm phần trăm [0,870, 1,715]. Đổi chéo sang cùng chọn một ảnh trừ hướng ngược là +0,388 [0,286, 0,512]. Tổng +1,664.

| Tỷ lệ chọn ảnh thắng ở cặp mới cùng chọn | B | C | Chênh, điểm % |
|---|---:|---:|---:|
| 98 nguồn khác cùng lớp | 70,442 | 72,955 | +2,514 [2,003, 2,983] |
| 24 lớp khác | 48,132 | 48,731 | +0,599 [0,151, 1,146] |

Chênh hiệu ứng +1,915 [1,174, 2,560]. Ở nhóm chuyển ngược, tỷ lệ ưu tiên ảnh từng thắng trên 98 nguồn cùng lớp giảm 1,248 [0,842, 1,652]. Các nhóm được xác định sau can thiệp. Đây là bằng chứng thiên lệch có điều kiện theo lớp trên những cặp đổi quyết định. Chưa chứng minh vật thể điển hình, nền hay hình dạng là nguyên nhân. Xác suất 72,955% chỉ so sánh giữa hai ứng viên. Không dùng các số liệu ngoài nguồn khi tính đặc trưng hay xếp hạng.
