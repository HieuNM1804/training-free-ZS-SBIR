# P990 · Giới hạn của phân rã qua phép chiếu từ vựng

**Bác diễn giải một nguyên nhân duy nhất ở P989.** Trên nửa đang xét, với nhóm có tỷ lệ đảo hạng tăng ở nửa kia, đổi hình học trước hai softmax cho +0,674 / +1,375 điểm phần trăm. Khi đổi cuối cùng, chênh lệch −0,952 / −2,468. Trung bình đóng góp qua sáu thứ tự là −0,485 [−1,382, 0,117] / −1,047 [−2,085, −0,246]. Đây là phân tích độ nhạy thứ hạng có nhãn, không suy ra nguyên nhân ngược lại.

P990 dừng vì kiểm tra nghịch đảo Gram vượt 1e−8. P990b dùng SVD mỏng, kiểm tra trực giao và tái tạo sai số tối đa 3,44e−15. Nghịch đảo bình phương giá trị kỳ dị nhỏ nhất làm đối chứng phi tuyến vượt miền KD ở 16.315.430 / 10.136.689 cặp. Không dùng cột thứ ba của ap làm điểm KD. Tái tạo 5 đối chứng P989 khớp mọi tỷ lệ đảo, cosine và P376 sai lệch AP tối đa 2,39e−7 so với P961. Không dùng để kết luận làm trắng giúp hay hại phương pháp. Kiểm tra tiếp bằng thay đổi trước softmax.

Mẫu 1.000 / 840, T4 48,89 / 31,91 giây. Bootstrap ghép cụm lớp 10.000 lần seed 42. Chạy p990b sau P989 và report990.py. [Thiết kế](plan.md) · [Sửa số học](plan990b.md) · [Bảng](effects990.csv).
