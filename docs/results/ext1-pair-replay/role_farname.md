# Tên hữu ích có thể xếp sau hạng hai

23/12/2026 · Ext‑1 phát triển · `research/source-excluded-kernel` trên `4922e206`. [Kế hoạch](role_farname-plan.md) · [Mã](../../../experiments/ext1_pair_replay/role_farname_report.py) · [Kết quả](role_farname.txt) · [Phép gốc](role_exchangemass.md).

Trong cặp bản vẽ cùng ảnh nguồn, bản có xác suất lớn nhất cao hơn cho tên, bản còn lại nhận tên. Đổi chỗ trọng số tên đầu và tên nhận. Đối chứng đổi với một tên có xác suất gần bằng tên nhận. Cả hai tên phải ở sau hạng hai. Dùng log tỷ số với tên đầu so với chênh logit hạng 1 và 2, biên số học 1e−4, kiểm tra lại với 1e−3. Lấy sai lệch lượng xác suất thay đổi dưới 5% như đối chứng cũ. Mỗi cặp tính AP trung bình hai bản, cân đều nguồn, bootstrap 25 lớp 5.000 lượt seed 42. AP chẩn đoán dùng sắp ổn định theo điểm double trên đủ 17.100 photo, giữ trùng. Không dùng làm AP chính thức.

| Hệ | Cặp | Nguồn | Thay bằng tên nhận | Đối chứng | Chênh [95%] |
|---|---:|---:|---:|---:|---:|
| B1 |14.162|1.805|+4,16|−1,15|+5,31 [4,06, 6,58]|
| Z |21.131|2.267|+3,19|−0,47|+3,66 [2,71, 4,76]|

Cả 25 lớp có hiệu dương. Đổi biên kiểm tra chỉ thay 3 cặp Z, không làm đổi kết luận. Việc chọn tên dùng bản khác cùng nguồn, chưa chứng minh cách tìm tên bằng một ảnh. Tần suất tên, lớp và độ khó chưa được khử. Mức tăng này chỉ dành cho các cặp được chọn, không được cộng vào mAP của baseline.
