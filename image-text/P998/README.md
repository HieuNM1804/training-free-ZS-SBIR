# P998 · Bất đồng của cosine và text khi giữ cùng sketch và ảnh đúng

Trên cùng cặp sketch và ảnh đúng, lấy một ảnh sai được P376 xếp đúng còn cosine N49/F49 xếp sai (C), và một ảnh sai cho kết quả ngược lại (H). Ghép theo độ lớn của hai chênh lệch. Có 24.885 / 29.191 bộ ba thuộc 966/1.000 và 816/840 truy vấn. Cố định mỗi query rồi lấy trung bình hai phía.

|Cách đọc|C, Ext‑1 / Ext‑2|H, Ext‑1 / Ext‑2|
|---|---:|---:|
|Cosine CLIP gốc|29,88 / 29,58|66,90 / 65,94|
|Qua từ, hai bên CLIP gốc|72,95 / 75,89|45,47 / 43,97|
|Qua từ, chỉ sketch gốc|72,48 / 78,49|19,34 / 20,80|
|Qua từ, chỉ photo gốc|81,02 / 80,24|46,36 / 42,91|

Không cách nào đạt đồng thời 55% hai phía. Không công nhận như phương pháp, không phối điểm. Kết quả điều kiện theo cặp, không phải mAP. Mẫu 64 ảnh đúng tối đa mỗi truy vấn, seed 42, 10.000 bootstrap cụm lớp. Sai số AP đối chứng tối đa 1,70e−7. T4 77,65 / 52,58 giây. Chạy p998 sau P961, rồi report998.py. [Thiết kế](plan.md) · [Bảng](effects998.csv).
