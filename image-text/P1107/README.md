# P1107 | Độ lệch mẫu thử so với toàn tập

P376 trên Ext‑2 đạt 75,322 toàn tập và 80,057 trên 252 sketch. Trong phép phân rã tuần tự, cân bằng lớp thêm 0,144 điểm, cân bằng nguồn trong lớp thêm 0,154, giữ các nguồn được chọn thêm 1,061 và chọn một bản vẽ trong nguồn thêm 3,376. Trên Ext‑1 hiệu ứng cuối là −1,666. Đây là phân rã mô tả, không chứng minh nguyên nhân.

Lấy 12 nguồn ngẫu nhiên mỗi lớp rồi một bản vẽ mỗi nguồn, 10.000 lần seed 42. Riêng Ext‑2, 1,19% lượt đạt ít nhất 80,057 theo số chưa làm tròn. Nếu giữ nguyên nguồn và chỉ thay bản vẽ, tỷ lệ là 2,22%. Chênh P376 trừ Z trên mẫu 2,227, toàn tập 2,036. Chạy audit.py --v114 <V114/full1> với dữ liệu P609 và đầu vào như P1090. Đã kiểm tra nguồn P609 trùng P291, P523 và các dòng mẫu P1104. Không dùng liên kết nguồn khi suy luận.
