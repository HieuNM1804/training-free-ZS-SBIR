# P880 · Dự báo sai lệch khi lấy trung bình hai phân bố từ

Chỉ hậu kiểm D trên 83 lớp tách biệt. Không chấm Ext. [Kế hoạch](plan.md) · [Bảng CI](results.csv). Dùng hai nửa tham chiếu luân phiên. Mức giảm sai số bình phương so với dự báo 0, phần trăm. CI ghép lớp 10.000 seed 42, cố định nửa cung cấp moment.

|Dự báo|Nửa chẵn|Nửa lẻ|
|---|---:|---:|
|Chỉ đường chéo|−4,57|−4,82|
|Đủ covariance|7,33 [4,67, 10,04]|6,12 [4,20, 8,17]|
|Tráo nguồn cùng lớp|7,91|5,69|
|Biết hướng chênh thật, chỉ hậu kiểm|76,83|84,77|

Đủ covariance hơn chỉ đường chéo 11,90 / 10,94 điểm phần trăm. So với tráo nguồn là −0,58 [−1,45, 0,45] và +0,43 [−0,15, 1,13]. Không đạt điều kiện riêng cho cặp, không chấm phương pháp trên Ext. Kiểm tra hướng thật dùng cả hai bản vẽ và trung điểm. Không thể coi đó là kết quả một ảnh.
