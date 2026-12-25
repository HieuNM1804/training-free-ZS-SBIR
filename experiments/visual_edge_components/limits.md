# Cận tăng AP do thay đổi ít ảnh đúng

Hậu kiểm độc lập với quyết định H1–H4. Xét AP@all với R ảnh đúng ở hạng r₁…r_R. Giữ nguyên trật tự tương đối của tất cả ảnh ngoài k ảnh đúng được phép đổi điểm, kể cả thứ tự hòa. Đưa chúng lên đầu tối ưu vì mỗi lần vượt một âm đều tăng AP. Chọn k dương cuối là tối ưu. Đổi một dương được chọn lấy một dương chưa chọn nằm sau nó chỉ có thể đưa sớm thêm một dương trong phần đuôi.

Kết quả đổi với k dương cuối đi trước là RΔAP = k − Σ_{i>R−k} i/rᵢ + Σ_{i≤R−k} k(rᵢ−i)/(rᵢ(rᵢ+k)). Bỏ số trừ, cực đại riêng từng hạng của tổng cuối. Dấu sai phân khi tăng r lên 1 là dấu của −r²+(2i−1)r+i(k+1), vì vậy làm tròn nghiệm dương lên cho cận trên. Với k=1 lấy r=2i và số hạng là 1/(4i+2). bound.py kiểm 16.065 lựa chọn trên bảng 9 ảnh trước khi lấy trung bình theo số truy vấn mỗi lớp.

Nếu chỉ ảnh nguồn hạng s, dương thứ j, được đưa lên đầu thì RΔAP=1−j/s+Σ_{i<j}(rᵢ−i)/(rᵢ(rᵢ+1)). Hạng dương đầu tiên f đã biết. Với i<j thì f+i−1≤rᵢ≤s−j+i. Chặn 2i vào đoạn và ép r₁=f để tính cận trên, lấy giá trị nhỏ hơn ở hai đầu để tính cận dưới. promote.py kiểm 5.110 trường hợp trên bảng 10 ảnh. Cận tất định trên thứ tự KD đã chấm, không phải CI.

Không chặn cách làm có thay đổi thứ tự tương đối của ảnh khác. Không chuyển cận sang AP@200. Tất cả chỉ phân tích sau chấm, không dùng để chọn ảnh hoặc điều chỉnh truy hồi.
