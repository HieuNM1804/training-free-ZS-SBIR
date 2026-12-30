# P1019 · Cận trên khi cần hai nhóm cùng phản đối P376

Phân tích sau chấm trên mẫu 1.000 / 840, đủ gallery. Mỗi nhóm chỉ nhận 25 hoặc 24 token trước block 1. Xét mọi cặp, kể cả cặp sát điểm. both cần cả hai phía phản đối, either cần ít nhất một, random tráo cách phân nhóm có cùng kích thước. DD cần DD phản đối. Nới lỏng mọi đồng điểm. Đây là các cận ngoài dùng nhãn.

| Mẫu | Điều kiện | Cận trên | Khi cấm giảm số hit | Tăng so P376 và CI 95% |
|---|---|---:|---:|---:|
| Ext-1 | both | 78.184 | 78.184 | 1.946 [1.435, 2.481] |
| Ext-1 | both_random | 77.705 | 77.705 | 1.466 [1.074, 1.905] |
| Ext-1 | either | 84.967 | 84.967 | 8.728 [6.856, 10.703] |
| Ext-1 | either_random | 84.231 | 84.231 | 7.993 [6.228, 9.916] |
| Ext-1 | DD | 78.125 | 78.125 | 1.886 [1.548, 2.280] |
| Ext-2 | both | 80.817 | 79.191 | 6.008 [4.315, 7.799] |
| Ext-2 | both_random | 79.330 | 78.365 | 4.520 [3.142, 6.035] |
| Ext-2 | either | 92.012 | 88.970 | 17.202 [12.298, 23.161] |
| Ext-2 | either_random | 91.881 | 89.017 | 17.071 [12.237, 23.039] |
| Ext-2 | DD | 78.199 | 77.657 | 3.389 [2.268, 4.730] |

Với mỗi ảnh đúng, đếm số ảnh sai bắt buộc xếp trước và sau. Trong bất kỳ thứ tự hợp lệ nào, ảnh đúng thứ i có ít nhất số ảnh sai xếp trước bằng phần tử thứ i khi sắp các cận dưới tăng dần. Lý do là i ảnh đúng đầu tiên đều phải thỏa cận đó với số ảnh sai trước ảnh đúng thứ i. Đảo thứ tự cho cận muộn nhất. Từ các hạng sớm và muộn này, dùng [P1011](../P1011/README.md) để lấy cận AP. Không khẳng định có một thứ tự cùng đạt mọi cận. Không dùng kết quả này làm điểm suy luận.

Loại yêu cầu đồng thuận kép vì cận Ext-1 dưới 80. Chỉ cần một nhóm phản đối có cận cao, kể cả chia ngẫu nhiên. Điều này chưa chứng minh tín hiệu hình học hay lợi ích có thể đạt. P1018 khớp từng kết quả KD. Bootstrap ghép lớp 10.000 seed 42. T4 192,65 / 147,43 giây. [Đăng ký](plan.md) · [Bảng](effects1019.csv). Chạy p1019.py sau P931b và report1019.py sau P1018b.
