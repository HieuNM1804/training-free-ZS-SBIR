# P187 · Ưu tiên chung giữa các bản vẽ làm đổi dấu phép đo nhận diện nguồn

Hậu kiểm từ P166 trên 10.490 cặp bản vẽ cùng nguồn của P186. Với ảnh nguồn i và đối thủ j, so biên cosine của một sketch với biên trung bình của 98 nguồn còn lại trong lớp. Dùng trọng số đều cho từng nguồn. Phép trừ cần nhãn và các bản vẽ khác nên chỉ được dùng để phân tích. Không đưa vào truy hồi hay tính lại mAP.

|Xác suất Psham ưu tiên đúng nguồn|Bản AP thấp|Bản AP cao|Hiệu cao trừ thấp và CI95|
|---|---:|---:|---:|
|Biên gốc|61,31%|58,72%|−2,59 [−3,94, −1,29]|
|Sau trừ ưu tiên chung|63,79%|65,47%|+1,67 [0,14, 3,44]|

Hiệu của hai chênh lệch là +4,27 [3,07, 5,58] điểm phần trăm. Độ tăng phương sai giữa 99 đối thủ giảm 0,00712 [0,00497, 0,00955]. H1–H5 đạt riêng lẻ. Cả hai nửa 49 nguồn và tiêu chí bỏ đóng góp 100 nguồn đều đạt biên tương đương đã khóa. Với CLIP gốc, hiệu sau trừ là +1,37 [−0,02, 2,92]. Không suy ra nhân quả hoặc khả năng tăng mAP từ dấu hiệu này.

Ext‑1 phát triển, giữ 17.100 ảnh và thứ tự KD. Tái lập audit.py trên Kaggle tại image của P166, check.py từ workspace với P186. [Khóa](plan.md) · [Kết quả](decision.json) · [Xác minh](source.json)
