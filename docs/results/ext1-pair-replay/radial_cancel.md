# Hai giả thuyết ở cấp photo đều trượt

18/12/2026, `research/radial-patch-moment` trên `e04f01ef`, Tesla T4. Sketchy Ext‑1 phát triển. [Kế hoạch](radial_cancel-plan.md) · [Mã](../../../experiments/ext1_pair_replay/radial_cancel.py) · [Dữ liệu](radial_cancel.npz) · [Tái lập](../../../experiments/ext1_pair_replay/radial_cancel_report.py) · [Số liệu](radial_cancel.txt)

Ghép photo cùng lớp có mức gây nhầm ở F gần nhau theo 23 lớp ngoài, rồi xét phía có chỉ số lớn hơn trên lớp còn lại. D là trung bình 1−cos giữa hai patch khác nhau theo độ dài vector, H là tổng bình phương tỷ trọng độ dài, K = D(1−H). Giữ đủ ảnh và thứ hạng. Bootstrap 25 lớp, 5.000 lượt seed 42, điều kiện trên ghép cặp.

| Chỉ số | Chênh đóng góp mAP | Chênh giảm đảo hạng, điểm phần trăm |
|---|---:|---:|
| D | −0,162 [−0,298, −0,031] | +0,057 [−0,002, 0,123] |
| H | −0,137 [−0,253, −0,034] | −0,031 [−0,059, −0,007] |
| K | −0,134 [−0,255, −0,014] | +0,055 [−0,005, 0,121] |

Cả hai dự đoán D và H đều không đạt tiêu chí dương đã định. [Hiệu ứng lặp trên từng photo](radial_recurrence.md) chưa có cơ chế giải thích. Không suy ngược rằng nên chỉnh hệ số cho D hoặc H.
