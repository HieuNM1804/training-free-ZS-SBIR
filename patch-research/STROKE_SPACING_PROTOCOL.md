# Giãn khe hẹp trong khung mực

[Chi tiết khi giữ kích thước](INK_SCALE_RESULTS.md) gợi ý kiểm tra khoảng cách giữa nét. Với lưới 32 pixel dịch đều, hai biên cách d pixel rơi vào hai ô khác nhau với xác suất min(1, d/32).

Trong từng hàng và cột, đặt độ giãn trong khe bằng nghịch đảo xác suất, ngoài khe bằng 1. Trung bình theo trục vuông góc, chuẩn hóa giữ hai đầu hộp mực. Tham khảo [chuẩn hóa chữ viết](https://web.tuat.ac.jp/~nakagawa/pub/2011/pdf/Truyen_ICDAR2011.pdf) và [lấy mẫu thích nghi](https://arxiv.org/abs/1809.03355).

So FP, P376 bốn bản với cùng bốn bản được giãn, đảo vị trí độ giãn và ghép đều với gốc. Dừng nếu ghép không vượt gốc và đối chứng đảo trên cả hai split.
