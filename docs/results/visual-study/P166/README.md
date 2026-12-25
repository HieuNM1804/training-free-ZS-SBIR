# P166 · Thiên lệch chung của photo chỉ chiếm một phần tư mức tăng biên trên cặp đã sửa

Bác H3. Khi FP đảo đúng một cặp CLIP sai, thay đổi trung bình của F chiếm 25.52 [21.47, 29.77]% mức tăng biên cosine. Mẫu số là tổng thay đổi biên trên các cặp này, có trọng số mất AP của CLIP. Tỷ lệ đó không đo phần mAP có thể phục hồi. P165 đo bất đối xứng trung bình nên không suy ra được kết quả này.

|Đầu đọc|mAP@all|m−F dương (%)|E dương (%)|E dương sau 1.000 (%)|
|---|---:|---:|---:|---:|
|CLIP|30.161|82.46 [78.78, 86.10]|34.09 [30.39, 38.04]|35.29 [31.11, 39.83]|
|NP|63.739|52.51 [45.27, 59.75]|79.06 [75.48, 83.01]|79.40 [75.21, 83.81]|
|FP|69.159|41.33 [33.78, 49.33]|85.93 [82.17, 89.82]|85.94 [81.29, 90.59]|
|Psham|70.353|38.73 [31.33, 46.88]|85.61 [81.70, 89.69]|84.54 [79.62, 89.60]|

H1, H2 và H4 đạt. Tỷ lệ đảo dấu sau trừ F giảm 43.73 [37.52, 49.65] điểm phần trăm giữa CLIP và Psham, mỗi bên trên lỗi riêng. E lấy trung bình trên sketch khác nguồn cùng lớp. Một E dương không có nghĩa đa số từng bản vẽ xếp đúng. P167 thay bằng từng sketch riêng và tách đóng góp có dấu.

FP so với CLIP sửa 26,624,417,959 cặp, làm hỏng 3,169,101,312 cặp. Có 1,405,268 lượt dương vào và 440,719 lượt ra top 200. Chênh mAP 38.998, 25 lớp cùng tăng. Riêng 34.57% tổn thất FP là lỗi mới. Psham là đối chứng.

14.179 sketch, 17.100 photo, 56.716 hàng cosine khớp SHA. Sai lệch AP tối đa 1.95e-07. [Kế hoạch](plan.md) · [Đối chiếu](sources.md) · [CI95 ghép 25 lớp](decision.json) · [Chuyển hạng](paired.json). Chỉ chẩn đoán trên Ext‑1. Tái lập từ số tổng bằng check.py và agg.npz. Mã posthoc.py chỉ chạy sau khi evaluator hoàn tất.
