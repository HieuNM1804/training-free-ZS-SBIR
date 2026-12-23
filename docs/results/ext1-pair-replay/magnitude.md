# Tại sao thay đầu đọc sketch tăng 19,93 mAP khi giữ nguyên photo?

[Kế hoạch](magnitude-plan.md) · [GPU](../../../experiments/ext1_pair_replay/magnitude.py) · [CPU](../../../experiments/ext1_pair_replay/magnitude_report.py) · [Dữ liệu](magnitude.npz) · [Thống kê](magnitude.txt)

Ext‑1 phát triển, 14.179 sketch và 17.100 photo giữ nguyên. Kiểm tra khôi phục hai đầu bằng vector sai lệch tối đa 1,20 × 10⁻⁷. Tái sử dụng AP ở hai đầu. Không có nguồn nào hòa tại ngưỡng top 10 trong lớp ở cả 8 trường hợp. Mọi hướng ở đây được định nghĩa theo độ lệch chuẩn điểm trên gallery. Tâm sketch cần nhiều ảnh và nhãn. Chỉ phân tích cơ chế.

| Đại lượng thay từ CLS qua fixed-prefix | Đóng góp mAP [95%] | Đúng nguồn top 10 trong lớp [95%] |
|---|---:|---:|
| Hướng phần dư từng query R |2,300 [1,237, 3,402]|0,269 [0,027, 0,506]|
| Hướng tâm D |0,073 [−2,757, 2,834]|0,354 [−0,242, 0,934]|
| Tỷ lệ độ lệch chuẩn điểm của tâm so với phần dư a |17,556 [14,296, 20,978]|0,929 [0,569, 1,303]|

Khi chỉ thay a, mAP đi từ 49,230 tới 66,529. Giữ a gốc và thay cả hai hướng chỉ đạt 51,510. Cả bốn phép thay a đều có hiệu ứng mAP dương trên 25/25 lớp. Chia tương tác theo 6 thứ tự, tỷ trọng của a là 88,1% của chênh hai đầu. Kiểm định quá nửa cho 2φₐ−Δ là +15,184 [10,512, 19,795] với mAP và +0,306 [−0,383, 0,963] với nguồn. Kết luận quá nửa chỉ đủ bằng chứng cho mAP. Tỷ lệ a phụ thuộc vào hiệp phương sai gallery. Chưa suy ra rằng độ dài Euclid quan trọng hơn hướng. Một đơn vị a có thể thay đổi khi chỉ xoay vector.
