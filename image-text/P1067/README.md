# P1067 · Khi hai sketch cùng thiên về một photo

Đo chẩn đoán trên Kaggle qua `research.ipynb`, chỉ sau khi [P1066](../P1066) kết thúc. Với mỗi lớp dùng 12 sketch và 28 photo từ các nguồn tách rời. Lấy đều mọi cặp lớp khác nhau, không đặt trọng số AP. So hai sketch hai lớp với hai photo. Gọi x, z là biên đúng của mỗi sketch. Nếu x+z dương, tổng ghép đúng thắng ghép chéo, kể cả khi chỉ một chiều thắng. Với P376 dùng log tích, với các cách đọc ảnh dùng cosine. Đo trung bình chênh điểm của hai photo trên các sketch ngoài hai lớp, rồi trừ khỏi x. Đại lượng này cần nhãn và nhiều sketch nên chỉ dùng hậu kiểm. P134, P162 và P630 là các tiền lệ cho phép phân tích.

| Mô hình | Tỷ lệ x âm, Ext‑1 / Ext‑2 | Giảm sau khi trừ, điểm phần trăm |
|---|---:|---:|
| CLIP | 19,19 / 19,46 | 12,22 / 12,79 |
| FP | 6,01 / 5,43 | 1,05 / 0,84 |
| N49/F49 cosine | 13,16 / 12,65 | 7,12 / 7,08 |
| P376 log | 4,69 / 3,79 | 0,31 / −0,33 |

Không ưu tiên sửa thiên lệch photo chung cho P376. CI95 của giảm là [−0,30, 1,03] và [−1,58, 0,60]. Bootstrap lớp sketch neo 10.000 lần, giữ cố định phần còn lại. Không suy ra giới hạn mAP hoặc cơ chế nhân quả. Đọc `summary.csv` bằng `python report.py` sau `python collect.py` trong phiên còn dữ liệu P1066.
