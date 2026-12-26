# P211 · Giới hạn của thay trọng số khi giữ thứ tự từ trên sketch

**Giả thuyết không đạt.** Với Best202 cố định phía photo, ước lượng cận dưới của phần mất AP bắt buộc là 1,925 điểm [1,454 đến 2,479]. Chỉ 10/25 lớp vượt 2 điểm. Tiêu chí yêu cầu cả cận dưới CI95 trên 2 và ít nhất 17 lớp. Bootstrap ghép lớp 10.000 lượt, seed 42. Đây là kiểm tra trên Sketchy Ext-1, 14.179 sketch, 17.100 photo kể cả trùng. Cùng một CLIP ViT-B/32 và một từ điển. Best202 đạt 76,763 mAP.

Mỗi truy vấn lấy 64 lượt theo phần mất AP cũ. Trong mẫu có 67.888 bộ ba phân biệt bị buộc sai trên 12.207 sketch. Chỉ dùng số cặp đã chứng minh cho cận trực tiếp 0,001159 điểm. Khối lượng cặp sai bị buộc ở hạng cũ ước lượng 2,108 điểm. Khi đổi hạng, hệ số quy đổi thay đổi. Không suy ra có thể đạt 98,075 mAP.

Ví dụ với hai token, chuẩn hóa L2 riêng từng vector của hai cặp đúng và sai ((0,75 0,25), (0,65 0,80)) và ((0,18 1), (0,72 0,10)). Cả hai sai với trọng số (1 0,8). Cặp đầu cần giảm trọng số thứ hai xuống dưới 0,692, cặp sau cần tăng lên trên 0,960. Mỗi cặp sửa riêng được. Không tồn tại cùng một trọng số sửa cả hai. Đây là ví dụ tổng hợp, chưa đo tần suất trên ảnh thật.

Hai T4 kết thúc thành công. Các chỉ số của 20 cấu hình khớp P206 từng sketch. Thử đảo gallery có hai trường hợp đổi vị trí trong top 200, không đổi thành viên top 200. Chênh chỉ số tối đa 1,88e−6. Giữ nguyên thứ tự chuẩn. Xem [khóa](plan.md), [chứng minh](prefix-proof.md), [thống kê](certificate.json), [xác minh](validation.json).
