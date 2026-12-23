# Thông tin nào còn trong hai chiều của cùng một cặp patch?

19/12/2026 · Chẩn đoán hậu nghiệm · `research/attention-displacement` trên `4922e206` · T4 · Ext‑1 phát triển. [MVP ghép tối đa](role_displace.txt) 70,217, đối chứng độc lập 71,543, cùng tổng vector ở cả hai. Không chỉnh công thức để cứu MVP. Câu hỏi là tương tác giữa các cặp vị trí hay thông tin giữa hai hướng đối nghịch trong cùng cặp đóng góp vào độ phân biệt của đối chứng độc lập.

Với đối chứng độc lập, chỉ xét mỗi cặp i<j một lần, x = zᵢⱼ, y = zⱼᵢ, r=‖x‖ và s=‖y‖. Hai hướng tương ứng chọn patch khác nhau làm vị trí cuối. Chuẩn hóa hướng u=x/r, v=y/s, quy ước hướng 0 nếu độ dài 0. Khi x,y cùng bằng 0 cả hai hạng dưới bằng 0. Có phân rã chính xác

$$
\frac{xx^\top}{r}+\frac{yy^\top}{s}
=\frac{(x+y)(x+y)^\top}{r+s}+\frac{rs}{r+s}(u-v)(u-v)^\top .
$$

Hạng bên trái cộng qua cặp chính là moment gốc của đối chứng độc lập. Hạng thứ nhất bên phải giữ toàn bộ tổng thông điệp attention sau trừ value trung bình. Hạng thứ hai có thể viết như moment của phần dư quanh trung bình có trọng số trong từng cặp. Tổng thông điệp của các phần dư bằng 0 cho từng cặp trước tính moment. Đây là quy tắc phương sai toàn phần. Không gán đó là thông tin ẩn riêng của CLIP vì công thức tự chọn phép phân rã.

Giữ cách lấy căn có dấu và cosine. Chấm riêng từng hạng trên đủ 14.179 sketch và 17.100 photo, giữ mọi bản trùng. So với đối chứng độc lập và với nhau, kiểm tra tỷ lệ trace của phần dư trong từng miền, sai số khôi phục moment và tổng vector phần dư. Dự báo là phần dư có thông tin lớp mà chỉ giữ hạng thứ nhất không lấy lại được. Chỉ giữ giải thích này nếu đối chứng đầy đủ hơn hạng thứ nhất qua CI dương ở cả mAP@all và mAP@200. Kiểm tra phụ là phần dư riêng so với hạng thứ nhất. Khoảng 95% theo bootstrap 25 lớp seed 42 với 5.000 mẫu. Dừng dòng nghiên cứu này sau phép phân tích, không dùng hai kết quả làm nhánh, không gộp điểm hay đổi cách ghép.
