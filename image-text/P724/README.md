# P724–725 · Khoảng cách cục bộ đi tới CLS nhưng chưa giải thích được mất mát AP

[Thiết kế](plan.md) · [Kết quả](result.csv) · [Đối chứng trung gian](effects725.csv). Chẩn đoán trên 83 lớp tham chiếu, 2.656 sketch và 1.328 photo. Cố định query CLS đầu block 12 ở mỗi sketch. Khôi phục khoảng cách đã mất giữa patch liền kề ngay sau attention block 11, giữ nguyên trung điểm. Bốn nhóm cạnh rời nhau trong từng phép thử. Đo AP rồi lấy trung bình các phép thử, không gộp dự đoán. Đối chứng tráo vectơ bảo toàn năng lượng đầu vào nhưng có thể đổi mức tác động lên đầu ra. Sau attention block 12, việc đổi patch không thay đổi CLS.

Trên P376 thay đổi +0,0115 điểm AP [−0,0048, +0,0285], không tách được khỏi tráo vị trí hay đảo hướng. Trên nhóm yếu trong 504 cặp lệch trên 20 điểm AP, thay đổi −0,0298. Đọc CLS nguyên bản tăng +0,0580 [0,0359, 0,0829]. Cả ba dùng cùng posterior text rồi dot với photo DD. Không suy rộng sang cosine ảnh gốc. Không đạt tiêu chí áp dụng lên Sketchy.

P725 tách thông điệp cuối thành (1−s)R + sVcls trong từng head. Đóng góp Shapley của thay đổi nội dung R và xác suất tự chú ý s lần lượt +0,0270 và +0,0310 điểm AP. Hiệu +0,0040 [−0,0105, +0,0176] không ủng hộ giả thuyết s chi phối. Sai số AP tuyệt đối trung bình khi tái lập CLS dưới 5e−7 trên thang 0–1. Bootstrap 10.000 lần theo lớp, seed 42. Không phát triển tiếp phép khôi phục này.
