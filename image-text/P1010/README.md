# P1010 · Liên thông của vùng ủng hộ cùng một từ

Dùng thứ hạng đóng góp của 49 patch P952b vào từ đóng góp nhiều nhất cho tích xác suất. Ở mỗi mức diện tích, tính số đỉnh trừ số cạnh cộng số mặt vuông trên lưới. So sánh hai dãy bằng khoảng cách L1. Bản đồ đã có ngữ cảnh và từ được chọn nhờ cả hai ảnh. Đây là chẩn đoán, chưa phải bằng chứng dự báo vùng độc lập. Đường đặc trưng Euler là [kỹ thuật đã có](https://doi.org/10.1093/gigascience/giad094).

| Tỷ lệ chọn đúng trên các bộ ba P376 | Ext-1 | Ext-2 |
|---|---:|---:|
| Đường Euler, CI lớp 95% | 49,00 [44,03, 53,78] | 48,16 [44,84, 51,79] |
| Tráo lưới photo | 46,18 | 48,79 |
| Từ cố định ngẫu nhiên | 49,55 | 54,25 |
| Chỉ chuẩn thông điệp | 47,90 | 51,16 |
| Chỉ xét đối thủ ở trên | 49,80 | 49,16 |
| Ghép thêm cosine | 49,69 | 48,39 |

Loại theo [đăng ký](plan.md). 1.000 và 476 bộ ba, nhóm cosine còn 321 và 155 truy vấn. Bootstrap ghép lớp 10.000 lượt seed 42. [Số liệu](effects1010.csv) · p1010 sau P952b và P931b rồi report1010.py. T4 13,99 / 9,67 giây, sai lệch điểm gốc dưới 6,4e-7, không đảo cặp gốc.
