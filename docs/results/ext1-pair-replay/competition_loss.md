# Cạnh tranh giữa 601 từ trên từng photo

[Kế hoạch trước phép thử](competition_loss-plan.md) · [GPU](../../../experiments/ext1_pair_replay/competition_loss.py) · [Số liệu](competition_loss.npz) · [Báo cáo](competition_loss.txt) · [Kiểm tra](../../../experiments/ext1_pair_replay/competition_loss_report.py)

Sketchy Ext‑1 phát triển, 14.179 sketch, 17.100 photo, Tesla T4. Nền `e04f01ef40504c31c564b8cfdf6853175ac83488`, `research/photo-competition-audit`. Chỉ chẩn đoán W0. Khớp từng AP gốc. Dùng log chính xác kép để phân rã, khoảng cách AP lớn nhất tới giao thức float32 là 0,0093 điểm. Khoảng 95% ghép theo 25 lớp, 5.000 mẫu, seed 42, gallery cố định.

| Phần mất AP trên 100 | W0 | Bỏ chuẩn hóa photo |
|---|---:|---:|
| Đảo riêng, từ đầu photo đúng cũng đóng góp lớn nhất cho cặp | 5,573 | 13,986 |
| Đảo riêng, hai từ khác nhau | 2,672 | 12,794 |
| Cùng đảo, có trọng số hạng riêng | 17,168 | 10,071 |
| mAP | 74,587 | 63,150 |

Bỏ mẫu số sửa cặp có chi phí 8,245 điểm nhưng sinh lỗi 26,780 điểm và giảm 7,097 điểm chi phí chung. Tổng −11,438 [−15,604, −7,660], chỉ 2/25 lớp tăng. Bác bỏ giả thuyết tổng thể. Ngay trong phần có thể sửa, đa số chi phí thuộc về photo đúng đã có từ dẫn đầu trùng với từ đóng góp chính. Không thể quy phần này cho nhiều vật thể hay nền vì không có nhãn vùng và trùng từ chưa đảm bảo đúng ngữ nghĩa. Tách tử và mẫu còn phụ thuộc quy ước trừ trung bình. Không thử thêm hệ số.
