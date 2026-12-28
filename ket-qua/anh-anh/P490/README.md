# P490 · Đọc patch cho các tên hạng 33–512

**Loại giả thuyết chính.** Đo trên toàn bộ 14.179 / 12.694 sketch rồi ghép được 1.819 / 2.004 truy vấn nhóm 33–512 với cùng tên trên sketch khác lớp. Tỷ lệ thắng 32 từ kề hạng là 90,71% / 91,99%. Đối chứng đạt 89,41% / 91,71%, chênh 1,30 [−0,11, 2,61] / 0,28 [−1,65, 1,99] điểm phần trăm, dưới ngưỡng 5.

Phụ sau khi thấy kết quả. Tỷ lệ chính tên đó lọt vào top 32 khi chỉ đọc patch cao hơn trên sketch đúng lớp 10,86 [3,59, 18,56] / 6,32 [0,54, 12,82] điểm phần trăm. Không đồng nhất với mAP. CI 95% theo lớp đích cố định đối chứng, 10.000 lượt seed 42. Chạy run.py launch rồi check với cache P484, matched.py, secondary.py. [Phép đo chính](test.csv) và [phụ](cross.csv).
