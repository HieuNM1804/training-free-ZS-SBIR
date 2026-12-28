# P561 · Kiểm soát cùng nhóm truy vấn

Trên từng sketch, R là tổng bình phương các tỷ trọng qᵢpᵢ/(qᵀp). So chênh R của ảnh đúng trừ ảnh sai, đơn vị điểm phần trăm. [P559](../P559/README.md) lấy ảnh đứng đầu trong hai nhóm. [P560](../P560/README.md) ghép ảnh đúng với hai ảnh sai kẹp điểm trong hệ số 1,01. Các CI 95% dùng 10.000 lần bootstrap ghép cặp theo lớp, seed 42.

| So sánh | Ext-1 | Ext-2 |
|---|---:|---:|
| Hai cực đại DD toàn mẫu |+15,06|+11,31|
| Hai cực đại trên 203 / 402 sketch ghép được ở top 200 |−0,24|+2,80|
| Ghép theo điểm trên cùng sketch |+4,17|+1,32|
| Hiệu ghép trừ cực đại |+4,41 [−3,46, 12,36]|−1,49 [−7,55, 5,50]|

Trong top 200, phần giảm khi đổi mẫu đã lớn. Khi xét mọi hạng, ghép được 994 / 833 sketch. Với đúng những sketch này, chênh R từ +15,07 / +10,93 còn −1,61 / −0,23. Hiệu là −16,68 [−22,81, −10,69] / −11,15 [−17,33, −5,24]. Ghép điểm và đổi cách lấy ảnh vẫn diễn ra đồng thời. Không thể gán toàn bộ thay đổi cho kiểm soát điểm. Không dùng kết quả để hiệu chỉnh truy hồi.

Chạy report.py với các tệp terms của P558–560. Xem [kết quả](paired.csv).
