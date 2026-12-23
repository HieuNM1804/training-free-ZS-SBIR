# Thu hẹp chênh lệch giữa hai dãy độ lớn có cần thiết không?

18/12/2026 · Sketchy Ext‑1 phát triển · `research/photo-moment-bisector` trên `e04f01ef` · Kaggle Tesla T4. [Kế hoạch](mass_profile-plan.md) · [GPU](../../../experiments/ext1_pair_replay/mass_profile.py) · [CPU](../../../experiments/ext1_pair_replay/mass_profile_report.py) · [Kết quả](mass_profile.txt) · [Dữ liệu](mass_profile.npz)

Giữ truy vấn C. G và C ở photo lần lượt dùng hệ số ‖mᵢ‖² và ‖mᵢ‖²/bᵢ. Với mỗi ảnh, sắp 49 hệ số, chuẩn hóa tổng 1 rồi đo Hellinger bình phương. Đại lượng này bỏ hướng và vị trí patch. Giữ mọi photo trong xếp hạng. Mã nguồn ảnh chỉ dùng trong phân tích. Bootstrap ghép theo 25 lớp truy vấn, 5.000 lượt, seed 42, gallery cố định.

| Nhóm photo | Khoảng cách G | Khoảng cách C |
|---|---:|---:|
| Nguồn của sketch | 0,05266 | 0,06006 |
| Cùng lớp khác nguồn | 0,06237 | 0,05610 |
| Khác lớp | 0,06499 | 0,05813 |
| 99 nguồn còn lại cùng lớp, phân tích bổ sung | 0,05877 | 0,06354 |

Khoảng cách giảm ở ảnh đúng lớp ít hơn ảnh sai lớp 0,00059, khoảng 95% chứa 0. Lợi thế của ảnh gốc so với 99 ảnh nguồn còn lại giảm 0,00263 [0,00193, 0,00340], giảm ở 25/25 lớp. Trong 8.359 truy vấn có lợi thế giảm, AP tăng 2,01 [1,14, 2,83] điểm. Với 5.820 truy vấn còn lại AP cũng tăng 2,01 [1,21, 2,87]. Đây là phân nhóm theo kết quả can thiệp, không phải ước lượng nhân quả.

Số patch hiệu dụng trung vị tăng từ 5,73 lên 14,51 ở photo, từ 4,62 lên 9,12 ở sketch. Tỷ trọng lớn nhất trung bình ở photo giảm từ 34,68% xuống 17,03%. Ở 6.566 truy vấn có khoảng cách tới ảnh cùng lớp khác nguồn tăng, AP vẫn tăng 2,02 [1,06, 2,87]. Thu hẹp khoảng cách của riêng phân bố độ lớn không phải điều kiện cần cho lợi ích trung bình ở nhóm này. Chưa giải thích được khớp hình dạng, nền hay ngữ nghĩa.
