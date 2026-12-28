# P436 · Khả năng thay thế từ trong phép dot

Loại theo [kế hoạch](plan.md). Mẫu P350, 1.000 / 840 sketch, 17.100 / 12.552 photo DD, CLIP ViT-B/32, β 90, 32.875 từ, CI bootstrap ghép theo lớp 10.000 lần seed 42.

|Điểm trên mẫu|Ext-1 @all|Ext-2 @200|
|---|---:|---:|
|DD|76,423|74,508|
|K q|58,740|60,061|
|Δ và CI 95%|−17,683 [−20,917, −14,596]|−14,447 [−19,753, −8,993]|
|Tráo từ|48,646|45,192|
|Bỏ đường chéo|35,315|36,460|
|Chuẩn hóa cột|76,598|73,050|
|Nhân tổng hàng|67,255|67,159|

Phần gốc trung vị chỉ còn 1,038% / 1,047% trọng số. Chuẩn hóa cột tăng ròng 40 / 57 tên top 32 nhưng giảm 1,458 điểm ở Ext-2. Với tên thật tồn tại trong từ điển, từ gần nhất có lớp AP cao nhất đúng 23/23 và 16/18 lần trên trung bình hai nửa P302. Đây là chẩn đoán có nhãn, không đại diện các từ dự đoán sai. Đẳng thức nhóm trên dữ liệu tổng hợp sai dưới 1e-12. Phép quy đổi điểm của KD thay đổi mAP ứng viên −0,00045 / +0,00212 điểm so với dot trực tiếp. Sai khác ở từng truy vấn Ext-2 có thể tới 5,020 điểm. Chỉ dùng giao thức KD để kết luận.

Chạy launch.py, fetch.py, report.py, account.py, diagnostic.py, start_round.py, fetch_round.py và verify_rounding.py với cache P302, P308, P350 và P351. [Điểm](scores.csv), [từ liền kề](neighbors.csv), [làm tròn](rounding.csv).
