# P961–962 · Từ chưa dùng có dự đoán được cặp đúng?

Nhóm 32.875 từ thành 5.342 thành phần liên thông theo một láng giềng gần nhất, chia nguyên nhóm bằng seed 42. Kiểm tra hai phía không có cạnh nào cắt ngang. Không đảm bảo tách mọi từ đồng nghĩa. P961 dùng trung bình có trọng số của vector từ đã trừ tâm trong từng nửa. Hai hướng AB và BA là phép thử riêng. Bootstrap cụm lớp 10.000 lần seed 42 trên mẫu 1.000 / 840 sketch và 17.100 / 12.552 photo. P376 đạt 76,238 / 74,810. AB 37,195 / 51,932. BA 42,569 / 52,649. Tráo vector ở B làm mất phần lớn khả năng truy hồi. Không có cơ sở thay P376.

P962 phát hiện nội suy điểm thô theo log điểm làm chính đối chứng tự so có tỷ lệ thắng gần 0 vì hàm mũ lồi. Sửa bằng thứ hạng trên hai ảnh sai và nội suy theo điểm thô, tự so đạt đúng 50%. Dùng thứ hạng, AB thắng 44,25 / 48,42% và BA thắng 39,00 / 44,22% ở bộ ba gốc. P953 và P954 vẫn không qua 55%. Dùng P962 thay bảng nội suy cũ để diễn giải. Không ảnh hưởng đến AP.

[Thiết kế](plan.md) · [Kết quả](effects961.csv) · [Kiểm tra](plan962.md) · [Bảng đã sửa](effects962.csv). Chạy p961 sau P931b rồi report961.py và report962.py sau P954. Hai T4, thời gian chấm 35,00 / 22,01 giây. AP đối chứng khớp từng sketch. Sai số kiểm tra KD dưới 1,8e-7.

## P963 · Bỏ cả nhóm từ đang giải thích cặp

Chọn thành phần có tổng tích xác suất lớn nhất riêng mỗi cặp. Đặt hai phân bố về điều kiện nằm ngoài thành phần đó. Hậu kiểm bằng tỷ lệ thắng trung bình trên hai ảnh sai cùng bộ ba. Không dùng kết quả này để sửa thứ hạng. P376 đạt 51,65 [45,15, 57,85] / 46,74 [38,10, 54,57]%, DD 51,05 / 50,21%. Đối chứng P376 bỏ một từ 53,10 / 44,54%, nhóm ngẫu nhiên 53,20 / 44,43%. Không bằng chứng đáng tin cậy rằng ảnh sai dựa nhiều hơn vào duy nhất một nhóm. Loại. Không dùng bootstrap như chứng cứ độc lập sau chọn giả thuyết. Tốn 3,00 / 2,36 giây từ cache. [Kế hoạch](plan963.md) · [Bảng](effects963.csv). Chạy p963 sau p961 rồi report963.py.
