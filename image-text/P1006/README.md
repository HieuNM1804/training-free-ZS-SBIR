# P1006 · Có nên đọc EOT trước block cuối?

Thử trên mẫu cố định P930 gồm 40 truy vấn mỗi lớp, đủ gallery, cùng vector ảnh P376, từ điển 32.875 token và beta 90. Đọc EOT bằng LayerNorm và projection cuối đã khóa tại mỗi block. Chỉ so 11 với 12 theo [kế hoạch](plan.md). Xem [đủ 12 tầng](effects1006.csv).

| Split | 11 | 12 | Δ mAP [CI lớp 95%] | Số lớp tăng | Giữ top 1 |
|---|---:|---:|---:|---:|---:|
| Ext-1 | 64.6228 | 76.2383 | -11.6155 [-16.174, -7.365] | 3/25 | 38.20% |
| Ext-2 | 63.6171 | 74.8097 | -11.1927 [-15.951, -6.081] | 2/21 | 37.62% |

Bác bỏ việc dừng sớm. Phép đọc cuối có thể chưa thẳng hàng với trạng thái trung gian nên chưa kết luận mất thông tin. Đây là phép dò tầng, không phải đề xuất novelty. Bootstrap ghép lớp 10.000, seed 42. Hai file NPZ lưu AP và top 1 từng truy vấn, thời gian và bộ nhớ. Mã tái hiện `python report1006.py`. Đã kiểm SHA, tái hiện từ điển cuối tuyệt đối và AP P376 sai số tối đa 0. Kiểm 2 truy vấn mỗi tầng mỗi split với KD sai số dưới 2e-7. Hai GPU T4 chạy 234,8 và 143,3 giây, đỉnh cấp phát 3,31 và 2,70 GB. prefix.txt chỉ là bản nháp ghép mã, dùng p1006.py.
