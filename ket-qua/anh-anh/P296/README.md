# P296 · Cosine trên các trọng số từ của DD

Chấm lại posterior độc lập P288, β=90, toàn bộ 32.875 từ cho photo. Ext‑1 có 14.179 sketch và 17.100 photo, mAP@all. Ext‑2 có 12.694 sketch và 12.552 photo, mAP@200. Đã tái lập dot gốc, hoán vị top 5 seed 42 và sàn 32 dot theo từng truy vấn.

Mỗi ô ghi Ext‑1 / Ext‑2. Chỉ cột tự chọn chạy không nhãn. Sàn giữ nguyên từ khác, chỉ nâng tên đúng nếu hạng thấp hơn k theo P294. Ngẫu nhiên dùng P288, hoán đổi tên đúng khi sai top 1 với một vị trí từ 1 đến k, lấy trung bình seed 42–46. Hai phép có nhãn giữ nguyên khi thiếu tên.

|k|Tự chọn, cắt sketch|Sàn hạng k|Ngẫu nhiên trong top k|
|---|---:|---:|---:|
|4|66,25 / 63,55|84,70 / 83,31|86,67 / 86,53|
|8|68,68 / 65,85|80,77 / 77,22|83,96 / 82,36|
|16|70,62 / 67,40|76,90 / 72,02|80,48 / 77,48|
|32|71,96 / 68,52|73,80 / 69,06|76,42 / 72,81|
|64|72,82 / 69,07|71,96 / 68,04|72,52 / 69,46|

Cosine đủ từ đạt 70,55 / 67,59. Dot gốc đạt 76,25 / 74,53. Sàn hạng 32 với dot đạt 81,93 / 82,63. Các phép dùng nhãn chỉ phục vụ chẩn đoán.

Các bảng scores.csv và random.csv gồm CI ghép theo cụm lớp. seeds.csv ghi từng seed. subsets.csv chỉ mô tả các nhóm truy vấn có sẵn tên chuẩn trong top k.
