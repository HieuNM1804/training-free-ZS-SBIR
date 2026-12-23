# Sau khi ghép lớp âm theo mức gây nhầm ở nguồn khác

Ext‑1 phát triển, `research/weight-moment-null` tại `e04f01ef`, CPU trên dữ liệu Tesla T4. [Kế hoạch](paired_prior-plan.md) · [Mã](../../../experiments/ext1_pair_replay/paired_prior_report.py) · [Số liệu](paired_prior.txt) · [Ô trắng](paired_depth.md)

Mỗi cặp bản vẽ có 24 lớp âm. Ghép 12 cặp lớp theo mức gây nhầm trên 99 nguồn khác cùng lớp đúng. Chênh tần suất trung bình giữa hai lớp giảm từ 0,05765 xuống 0,02086. Báo phần trong từng cặp lớp, sau trừ trung bình cặp. Đây là chỉ số chẩn đoán có nhãn, không đo theo mAP.

| Hệ | Ô trắng, tất cả | Ô trắng, chênh AP ≤ 2,5 điểm | Ô biến thiên, chênh AP ≤ 2,5 điểm |
|---|---:|---:|---:|
| R | −0,312 | −0,154 [−0,228, −0,080] | 1,109 |
| B1 | −0,134 | −0,019 [−0,071, 0,033] | 0,704 |
| W0 | −0,193 | −0,051 [−0,094, −0,004] | 0,620 |

Dấu âm còn ở R trong cả hai điều kiện. B1 trượt ở nhóm khớp chặt. Không suy rộng cho cả ba hệ. Tín hiệu ở ô có biến thiên dương trên 25/25 lớp. Tần suất ghép vẫn khác nhau, phân tích này không loại hết thiên lệch theo lớp. Bootstrap 5.000 lượt, seed 42, cụm lớp truy vấn.
