# P437 · Ghép hai từ gần nhất hai chiều

Loại theo [kế hoạch](plan.md). Cả hai split dùng chung 5.342 cặp trong 32.875 từ, β 90, CLIP ViT-B/32, dot với mọi photo DD. AP và hạng tên của DD trùng từng truy vấn P376. CI ghép lớp 10.000 lần seed 42.

|Phép đọc|Ext-1 @all, 14.179|Ext-2 @200, 12.694|
|---|---:|---:|
|DD|76,251190|74,526757|
|Cộng xác suất của cặp|76,117138|74,162197|
|Δ và CI 95%|−0,134 [−0,725, 0,430]|−0,365 [−1,559, 0,684]|
|Trung bình cặp|76,164864|74,530162|
|Tráo cặp|74,977830|73,861581|
|Chọn DD hoặc cộng bằng nhãn, chỉ chẩn đoán|76,900455|75,810325|

Ngay cả chọn hoàn hảo giữa hai cách đọc cũng không thể đạt 80. Ghép hai chiều là một đối chứng có tiền lệ trong nhận dạng tương ứng. Không nhận đóng góp mới. Kết luận chỉ áp dụng cho cách ghép đã khóa.

Dùng thứ tự ID từ để phân xử hòa hạng 32, Ext-2 có 377 lượt vào và 99 lượt ra. Nhóm vào đóng góp +0,067 điểm mAP, nhóm ra −0,049, nhóm luôn trúng +0,079 và nhóm luôn trượt kể cả không có tên −0,462 [−1,408, 0,261]. Thay quy ước hòa, mức trúng ròng vẫn tăng 252 đến 284. Chênh AP nhóm trượt không có ý nghĩa thống kê. Phân rã sau chấm không chứng minh nguyên nhân. Ext-1 mất ròng 19 theo ID. Ties chỉ ảnh hưởng phép đo hạng tên phụ.

Tái lập từ P376, P308 và P350 trên training-free.ipynb bằng launch.py, fetch.py, report.py, launch_ties.py, fetch_ties.py và tie_report.py. Xem [khóa](locked.json), [điểm](scores.csv), [hòa](tie_report.csv) và [kiểm tra](checks.json).
