# P238 · Hai đường của CLS ở block cuối

Ngày 27/12/2026. **Bác bỏ 01**. Cả hai split dùng để phát triển, có bốn lớp chung. Dùng toàn bộ 14.179 × 17.100 và 12.694 × 12.552, mỗi sketch RGB một lần, giữ photo trùng. Xem [thiết kế](plan.md) và [bảng điểm](scores.csv) có bootstrap cặp theo lớp 10.000 lần seed 42.

Viết a là thông điệp 49 patch với truy vấn cố định, c là residual CLS, F là MLP sau LN₂. Kiểm tra a+i·c+F(a+j·c) rồi chiếu như CLIP. Photo dùng 11. Chỉ 01 là đề xuất đã khóa. Các hàng còn lại là đối chứng.

| Điều kiện | Ext‑1 mAP toàn bộ | Ext‑2 mAP@200 |
|---|---:|---:|
| CLIP | 30,161 | 36,176 |
| Route thị giác 11 | 59,186 | 63,045 |
| Route thị giác 01 | 56,999 | 63,799 |
| Dot β=100, 11 | 76,721 | 73,101 |
| Dot β=100, 01 | 71,107 | 68,593 |
| Dot β=90, 11 | 76,469 | 73,458 |
| Dot β=90, 01 | 70,912 | 68,838 |
| Dot β=90, 01 khớp độ lệch chuẩn 11 | 70,795 | 69,157 |

Khi giữ ngữ cảnh MLP, xóa residual trực tiếp làm mất 5,557 [3,085 đến 8,164] và 4,619 [1,637 đến 7,482] điểm. Mất 8,783 và 8,849 điểm trong nhóm trượt tên. Hiệu ứng tương tác 11+00−01−10 là 1,67 và 1,90 điểm Dot. Không thể giải thích hết bằng thay đổi độ giãn logit. Đối chứng độ giãn chưa kiểm tra phân phối theo từng từ. Hướng sửa không đạt ngưỡng. Tính mới của phân tích chưa xác lập.

Kiểm tra độc lập trên mẫu sau chấm với 240 photo. Đổi thứ tự và khởi động mới không đổi top 200 hay AP, sai khác điểm tối đa 2,39e-7. Đối chiếu P236 và P237 theo từng truy vấn, sai khác mAP tối đa dưới 0,0001, nhưng có chênh đến 1,19 điểm AP cho từng sketch Ext‑2. Tỷ lệ hòa ở đuôi lớn. Kết quả P238 không lưu thứ hạng từng cặp. Không kết luận phân rã lỗi ở mức cặp. Các bảng hindsight và repeatability dùng nhãn sau chấm để đo giới hạn, không được dùng dự báo. Các lần a, b lỗi khởi động, c dừng theo yêu cầu cũ. Chỉ d đủ truy vấn.
