# Cận trên khi cùng một photo giữ cùng độ dễ gây nhầm với mọi truy vấn

Khóa phép phân tích sau khi hai thí nghiệm [độ khuếch đại](response-protocol.md) và [tham số không nội dung](content-free-protocol.md) đều trượt tiêu chí. Không tạo bảng xếp hạng truy hồi. Không dùng các thống kê có nhãn để làm thuật toán. Chỉ dùng các bản ghi lỗi đã có của fixed-prefix trên Ext‑1.

## Đại lượng cần giới hạn

Lấy một cặp e gồm hai hàng photo khác chỉ số, cùng lớp và khớp theo lưới chuẩn độ dài × lượng cạnh như trước. Với lớp truy vấn c khác lớp photo, ký hiệu $d_{ec}$ là chi phí AP mà photo thứ nhất gây ra trừ chi phí photo thứ hai ở nhóm nguồn đang đo. Chia đều trọng số 50 nguồn trong mỗi lớp của mỗi nửa. Một thứ tự cố định theo photo cho một dấu $s_e\in[-1,1]$ không đổi theo c. Hệ số đồng thuận có trọng số độ lớn chênh lệch bị chặn bởi

$$
T=\frac{\sum_e s_e\sum_c d_{ec}}{\sum_{e,c}|d_{ec}|}
\leq U=\frac{\sum_e|\sum_c d_{ec}|}{\sum_{e,c}|d_{ec}|}.
$$

Dấu tối ưu theo tổng chi phí trên các lớp truy vấn cho từng ảnh đạt cận này nếu biết trước toàn bộ lỗi. Với đối chứng không trọng số độ lớn, thay d bằng dấu d, hòa góp 0 ở tử số và chia cho tổng số cặp nhân 24. Cận khi đó có thể lỏng vì đa số quyết định theo cặp không nhất thiết bắc cầu. Cả hai cận cho phép dùng chính dữ liệu đang đánh giá để tạo cận. Đây không phải là điểm của thuật toán hợp lệ. Mọi cận là về thứ tự **chi phí ảnh sai theo lớp**, tuyệt đối không phải cận mAP hay cận cho đặc trưng ảnh dùng cùng truy vấn.

## Đối chứng nguồn và lớp

Với cùng các cặp ở nhóm kiểm tra, xây dựng ba đối chiếu trên nhóm nguồn còn lại. Một là dấu chênh lệch tổng chi phí qua cả 24 lớp, cố định cho từng cặp. Hai là dấu tổng trên 23 lớp trừ lớp c. Ba là dấu ở chính lớp c. Điểm của cách ba có thể vượt U vì mỗi c có thể có dấu khác. Đảo hai nửa nguồn và lấy trung bình. Tính riêng từng lớp photo rồi lấy trung bình 25 lớp. Ghi thêm tỷ lệ cặp có cả hai chiều dấu trong cùng một nửa khi xét 24 lớp truy vấn.

Ba phép thử chính cho mỗi cách tính trọng số là cách ba trừ cận, cách ba trừ cách một và cách ba trừ cách hai. Bootstrap cụm lớp photo 50.000 lần với seed 42 và Bonferroni cho sáu phép thử. Phạm vi chính là 62.261 cặp đã khớp theo lưới 10 × 10. Kiểm tra độ nhạy bằng lưới 5 × 5 và tất cả cặp cùng lớp. Không loại hàng có nội dung trùng. Chỉ kết luận có quan hệ phụ thuộc lớp **vượt cận** nếu cận dưới dương. Nếu chỉ hơn cách một hoặc cách hai, kết luận giới hạn ở đối chứng tương ứng. Báo cả hai biến thể để phân biệt số lượng cặp và mức độ gây lỗi.
