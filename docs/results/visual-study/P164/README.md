# P164 · Mức ưu tiên photo trên cùng 35.488 cặp

Trên cùng cặp nguồn trong lớp, C dương nhưng |D| lớn hơn C ở cả CLIP gốc và Psham. Mỗi lớp còn 1.004–1.946 cặp. D là nửa hiệu hai biên đúng. E là hiệu điểm hai photo lấy trung bình trên 98 sketch còn lại cùng lớp. F dùng 2.400 sketch ngoài lớp. Đo 100 × (1−Σ(D−F)²/ΣD²) hoặc thay F bằng E. Không khớp hệ số, không dùng các trung bình này trong truy hồi.

|Đầu đọc|F giải thích [CI95]|E giải thích|F đúng dấu|
|---|---:|---:|---:|
|CLIP|83,90 [81,00, 86,60]|95,11|92,23|
|NP|26,36 [19,70, 32,91]|85,79|70,57|
|FP|9,02 [3,01, 15,37]|83,39|63,17|
|Psham|3,31 [−3,30, 10,00]|82,77|60,10|

Trên giao này, CLIP trừ Psham đạt 80,59 [73,64, 87,71] điểm về F. E trừ F ở Psham đạt 79,46 [71,60, 86,24]. Hai bước CLIP → NP và NP → FP làm F giảm 57,54 [51,96, 63,76] và 17,34 [12,33, 22,00]. Cả ba dự đoán đạt. Kiểm tra cả 123.750 cặp giữ dấu và khớp P163. Chưa tách thành phần giảm do độ lớn của D. E, F là phép chẩn đoán sau chấm. Chưa suy ra đóng góp vào mAP giữa lớp.

Ext‑1, bootstrap ghép 25 lớp 10.000 lượt seed 42. Tham chiếu cố định. [Khóa](plan.md) · [Số liệu](decision.json).
