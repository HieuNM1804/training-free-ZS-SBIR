# P447 · Thêm một từ có thể đưa photo đúng lên đầu không?

Chẩn đoán có nhãn trên P442. Giữ mọi photo DD, đặt d bằng xác suất lớn nhất của sketch q. Với mỗi từ j, đo max điểm photo đúng trừ max điểm photo sai sau khi thêm d vào tọa độ j. Đòi biên dot float64 lớn hơn 1e−12. Nhãn chỉ dùng hậu kiểm. Hai lựa chọn tốt nhất và tên thật đều cần đáp án. Đây là tỷ lệ truy vấn được sửa ở vị trí đầu tiên, không phải mAP.

|Nhóm P445 có tên thật ngoài top 32|Ext-1|Ext-2|
|---|---:|---:|
|Truy vấn|1.463|1.449|
|Có ít nhất một từ trong 32 sửa được|141 (9,64%)|196 (13,53%)|
|Tên thật sửa được|1.292 (88,31%)|1.342 (92,62%)|
|Chỉ tên thật sửa được|1.167|1.154|
|Chỉ ứng viên trong 32 sửa được|16|8|
|Chênh ghép lớp, điểm phần trăm|78,67 [66,56, 87,69]|79,09 [70,24, 85,29]|

Trên toàn nhóm P445, tỷ lệ có một từ trong 32 sửa được chỉ 12,98% / 19,92%, thấp hơn ngưỡng 50%. Sai số đối chiếu dot trực tiếp dưới 2e−18. Kiểm tra bằng cả hạng và ID cho cùng nhóm. Không kết luận về mức tăng khác, cách thay nhiều tọa độ hoặc mAP. Không chứng minh được cách tìm từ ngoài top 32 bằng sketch. Bootstrap lớp ghép 10.000 lần seed 42.

Tái lập từ P376, P442 và P445 bằng launch.py, fetch.py, report.py, contrast.py. [Kế hoạch](plan.md), [đối chiếu](contrast.csv), [kết quả](results.csv).
