# P171 · Ép các head dùng một tổ hợp patch chung không cải thiện khả năng truy hồi theo lớp

**Loại.** Nếu lỗi do các head ghép nội dung không tương ứng, phép chiếu lên bao affine của 49 vector cùng vị trí phải sửa các cặp mà cả CLIP và FP đều sai. Tỷ lệ sửa theo trọng số mất AP thấp hơn MeanAttn 2,86 điểm phần trăm và thấp hơn Sham 6,41 điểm. Cả ba giả thuyết đều trượt.

|Cách đọc|mAP toàn bảng|mAP@200|
|---|---:|---:|
|CLIP|30.161|42.341|
|FP|69.159|77.421|
|Qproj|70.186|78.325|
|P01|70.326|78.678|
|Psham|70.353|78.495|
|MeanAttn|68.060|76.784|
|Both|68.907|77.294|
|SharedLogit|68.256|76.901|
|Sham|63.731|73.696|
|Angle|68.323|76.908|
|Average|34.481|46.990|
|Sketch|68.992|77.466|
|Photo|68.981|77.312|

Both hơn CLIP 38,746 [34,117, 43,594] nhưng kém FP 0,252 [−0,652, +0,159] và kém Psham 1,446 [−2,312, −0,644]. So FP, sửa 989.687.655 cặp và làm hỏng 1.335.573.380. Dương vào top 200 là 185.645 lượt, ra 190.752. Thắng ảnh cùng lớp của đúng nguồn tăng 1,036 điểm phần trăm. Biên giữa các dương khác và âm giảm 0,00509. P172 kiểm tra loại độ dễ của từng ảnh nguồn.

Ext‑1 phát triển, 14.179 sketch đi từng ảnh, 17.100 photo, 142 phần khớp hai tệp đầy đủ. Kiểm tra đổi thứ tự gallery có sai số số học ở thành phần chia theo hạng nên chưa đạt so khớp tuyệt đối. Không đổi cách chấm. CI95 ghép 25 lớp, 10.000 lần, seed 42. Tái kiểm bằng smoke.py, finish.py và source_effects.py từ gốc workspace cùng kho kết quả evaluator. [Khóa](plan.md) · [Tiền lệ](sources.md) · [Quyết định](decision.json) · [Nguồn](interaction.json) · [Thứ hạng](paired.json) · [Xác minh](validation.json).
