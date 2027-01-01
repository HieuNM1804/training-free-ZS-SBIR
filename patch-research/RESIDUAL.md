# Ảnh lân cận có lặp lại mô tả riêng của ảnh đích?

## Dự đoán trước khi đo

Đây là phân tích hậu nghiệm sau `c1018ade`. Kết quả hoán đổi ảnh và điểm AP đã biết. Không đề xuất hoặc điều chỉnh hàm truy hồi. Dùng nhãn cho chẩn đoán ngoại tuyến. Giữ nguyên 200 ảnh, năm hoán vị, cách đọc QG và từ điển. Đo trước phép bình phương và chuẩn hóa.

Với ảnh $i$ lớp $c$, đặt $z_i=p_i-\bar p_c$ là phần lệch khỏi phân bố từ trung bình cùng lớp. Nếu chỉ giữ thành phần lớp và hoán vị ngẫu nhiên trong từng lớp, loại chính $i$, kỳ vọng của trung bình phần lệch bằng $-f_{ic} z_i/(n_c-1)$ với $f_{ic}$ là tỷ lệ lớp c trong lân cận và $n_c$ là số ảnh lớp c. Đẳng thức do tổng phần lệch trong lớp bằng 0. Hiệu chỉnh này tránh nhầm hiệu ứng loại chính ảnh với tương quan âm.

1. Đo A bằng tích vô hướng giữa $z_i$ và trung bình phần lệch lân cận đã trừ kỳ vọng trên. Nếu ảnh gần lặp lại cách mô tả riêng, A phải lớn hơn sau hoán đổi.
2. Đo B bằng tích vô hướng giữa phân bố từ lân cận và hiệu hai trung bình phân bố từ sketch cùng lớp và khác lớp với ảnh đích. Nếu phần lặp làm suy yếu bằng chứng phân biệt theo sketch, B gốc phải thấp hơn sau hoán đổi.

Tính hiệu gốc trừ trung bình năm hoán đổi cho từng ảnh. Bootstrap ghép cặp 10.000 lần theo lớp ảnh, seed 42. Chỉ giữ cả hai dự đoán khi khoảng 95% của A dương và B âm trên cả hai split. A dương đơn lẻ chưa chứng minh đây là nhiễu. B không đo AP, chưa xác lập trung gian nhân quả. Hai split đều đã được khảo sát trước.
