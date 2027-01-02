# Chấm trực tiếp sketch và photo

Mã Python và JSON cùng tên. Hậu tố `_1` là Sketchy Ext-1, `_2` là Ext-2.

| Thí nghiệm | Mã | Kết quả |
|---|---|---|
| FP và P376 | [matched_grade](matched_grade.py) | [Bốn bản](../MATCHED_BASELINES_RESULTS.md) |
| Hiệu chỉnh FP | [canvas_span](canvas_span.py) | [Giấy trắng](../CANVAS_SPAN_RESULTS.md) |
| Chẩn đoán | [matched_margins](matched_margins.py) | [Giữ hai photo](../MATCHED_MARGINS_RESULTS.md) |
| Cùng khung | [diptych](diptych.py) | [Tương tác](../DIPTYCH_RESULTS.md) |
| Chọn patch bằng hình | [fp_probe](fp_probe.py) | [Ảnh nguồn](../FP_PROBE_RESULTS.md) |
| Chọn patch bằng từ | [fp_word_probe](fp_word_probe.py) | [Từ dự đoán](../FP_WORD_PROBE_RESULTS.md) |

Trong [CSV](direct_scores.csv) có mAP, P@K, % trắng, hạng đúng đầu tiên và số ảnh đúng trong top 200. Seed 42. Bootstrap 10.000 lần theo lớp.

[Mục tiêu](../GOAL.md) · [Thử nghiệm patch trước đây và mã suy luận](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/f42b7d6f/patch-research/patchstudy/README.md)
