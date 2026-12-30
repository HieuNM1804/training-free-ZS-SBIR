# P937–938 · Thay đổi quy tắc ngắt attention đảo chiều kết luận

Hiệu mAP ngẫu nhiên trừ xen kẽ +9,83 / +8,47 khi ngắt hết và −2,94 / −2,78 khi giới hạn khối lượng mà mỗi hàng chuyển. Dù giữ trọng số CLS và self, chênh lệch vẫn đổi dấu. Tác động trung bình của quy tắc ngắt trừ tác động cách phân phối lại là +12,08 [9,06,15,17] / +12,67 [7,97,17,08]. Không suy ra causal effect của vị trí. Cắt hết còn thay đổi tính liên thông. Hai luồng có thể có đầu vào khác nhau ở các tầng sau. [Số](effects938.csv).

Bootstrap ghép lớp 10.000 seed 42, chỉ mẫu phát triển. Xem plan, report và dữ liệu NPZ cùng thư mục.
