# Phép chiếu photo vượt mốc mAP nhưng chưa chứng minh lợi ích riêng

[Đối chứng hai miền trên cùng mã](mass_swap.md) cho 72,041 mAP khi dùng moment điều kiện trên cả hai miền. Hiệu ứng của phép chia theo attention lớn hơn ở photo.

17/12/2026, `research/photo-moment-bisector`, nền `e04f01ef40504c31c564b8cfdf6853175ac83488`, Kaggle Tesla T4. Sketchy Ext‑1 phát triển, CLIP ViT‑B/32 đóng băng, 14.179 sketch và đủ 17.100 photo. Từng ảnh độc lập, không tuning. 5.000 bootstrap ghép 25 lớp, seed 42, giữ cố định gallery. Chưa hiệu chỉnh cho nhiều phép thử.

[Kế hoạch và nguồn](bisector-plan.md) · [Mã](../../../experiments/ext1_pair_replay/bisector.py) · [Dữ liệu](bisector.npz) · [Kiểm tra](../../../experiments/ext1_pair_replay/bisector_report.py) · [Bảng](bisector.txt)

Giữ truy vấn moment. Chiếu biểu diễn photo P lên mặt phẳng cách đều hai cách đọc moment của chính photo, sau đó chuẩn hóa. Góc dịch trung vị 16,79°. Mỗi vector tam giác có 131.328 phần tử, khoảng 8,37 GiB cho 17.100 photo float32. So với moment, mAP tăng 0,660 [0,108, 1,230], P@100 giảm 0,285 [0,052, 0,506]. Xác suất chọn đúng nguồn trong cặp tăng 1,075 điểm phần trăm [0,850, 1,305], tăng ở 25/25 lớp. Xác suất hai sketch chọn cùng ảnh giảm 2,055 điểm [1,503, 2,613]. Xem [cách tính](mass_vote.md).

| Biểu diễn photo | mAP | P@100 | Đúng nguồn trong cặp, % |
|---|---:|---:|---:|
| Hạng một P | 71,633 | 78,477 | 60,349 |
| Chiếu cách đều | 72,293 | 78,192 | 61,425 |
| Phản chiếu cùng góc | 68,574 | 78,650 | 58,579 |
| Về moment cùng góc | 72,360 | 78,128 | 61,575 |
| Trung điểm đơn vị | 72,393 | 78,057 | 61,707 |
| Moment đầy đủ | 72,041 | 77,670 | 61,997 |

## Kết luận khi đối chiếu cơ chế

MVP tăng 3,134 [2,025, 4,275] so F zero-data và 2,904 [0,449, 5,585] so 69,389 dùng chuẩn hóa từ 4.096 ảnh seen. So B1 tăng 3,490 [−0,880, 8,666]. Đạt mốc sàng lọc pure visual. Riêng phần chiếu chưa chứng minh được lợi ích đặc thù. Đối chứng kéo về moment cùng góc cho chênh MVP trừ đối chứng −0,067 [−0,326, 0,170]. So trung điểm, chênh là −0,100 [−0,377, 0,158], tỷ lệ đúng nguồn thấp hơn 0,282 [0,020, 0,559] điểm phần trăm. Góc trung vị giữa MVP và trung điểm 11,02°. Không giữ tuyên bố về tính cần thiết của điều kiện cách đều. Không chọn lại đối chứng có điểm cao làm đóng góp.

Trung điểm là đối chứng giản lược khi lấy chính P thay cho cách đọc hạng một B. Chênh với F +3,234 [2,101, 4,360], với mốc lịch sử +3,004 [0,491, 5,752]. Moment đầy đủ ở cả hai miền đã đạt 72,041 và chọn nguồn tốt nhất trong bảng. Hiệu ứng được hỗ trợ hiện tại là vai trò của việc mô tả nhiều hướng trên cả hai miền. Các dữ liệu chưa cô lập nguyên nhân ở cấp pixel hay chứng minh cải thiện ngoài Ext‑1.

- [Kế hoạch cùng góc](bisector_angle-plan.md) · [Mã đảo chiều](../../../experiments/ext1_pair_replay/bisector_mirror.py) · [Mã cùng góc](../../../experiments/ext1_pair_replay/bisector_toward.py) · [Kiểm tra](../../../experiments/ext1_pair_replay/bisector_angle_report.py) · [Số liệu](bisector_angle.txt)
- [Kế hoạch đối chứng bỏ B](bisector_endpoint-plan.md) · [Trung điểm](../../../experiments/ext1_pair_replay/bisector_mid.py) · [Moment đầy đủ](../../../experiments/ext1_pair_replay/bisector_full.py) · [Kiểm tra](../../../experiments/ext1_pair_replay/bisector_endpoint_report.py) · [Số liệu](bisector_endpoint.txt)
