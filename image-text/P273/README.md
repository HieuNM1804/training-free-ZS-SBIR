# P273 · 27/12/2026 · Hai tên của một đối tượng

Khóa trước khi chạy. Ở P270, 6,28 và 5,48 điểm mất từ việc đảo dấu của hai tên xuất hiện khi tên đúng ngoài 32 từ đầu. Chọn từ tốt nhất bằng nhãn đạt 85,48 và 89,73. Dùng hiệu quả trung bình của từ từ các truy vấn khác chỉ cho 77,54 và 70,95 dù biết nhãn các truy vấn ấy. Giả thuyết là một từ chỉ hữu ích cho từng truy vấn, nhất là khi một tên khác cùng gợi vật thể mà không phụ thuộc vai trò trong câu. Nếu không có hai cách gọi thì kỳ vọng hỏng, đặc biệt ở truy vấn dễ.

Một cơ chế. Trên 32 từ đầu của sketch, Lij = 90 lần cosine với câu a drawing of a X, also known as a Y. Loại đường chéo. Phân phối gần softmax toàn bảng nhất theo KL(P||softmax L) dưới ràng buộc P đối xứng là Pij tỉ lệ exp((Lij+Lji)/2). Lấy tổng hàng làm phân phối truy vấn thay thế, giữ nguyên photo và tích vô hướng. Không bỏ phiếu ảnh, không pha trộn điểm. Một nguồn CLIP, cùng 90. So phân phối gốc, top32 một từ, chỉ hàng, chỉ cột và đối xứng khi thay cụm đồng tham chiếu bằng with a. Phải hơn Route 1,5 cả hai, CI95 cụm lớp dương, tăng số sửa so với phá và thắng cách đồng xuất hiện cũng như từng vai. Không cứu bằng đổi hệ số. Nhóm kiểm tra là tên ngoài 32 từ so với tên đứng đầu. Ghi chi phí K bình phương.

Đối chiếu Xie et al., ICLR 2026, Unlocking the Power of Co-Occurrence in CLIP, đồng xuất hiện nhiều nhãn, dual prompts. PC-CLIP, arXiv 2409.09721, huấn luyện hiệu ảnh với mô tả khác biệt sinh sẵn. Phần cần chứng minh riêng là ràng buộc đổi vai trong cùng vật thể và tín hiệu lợi ích vượt sự đồng xuất hiện. Nếu không thắng không nhận novelty. Chưa xác lập tính mới.


## Đánh giá

Loại. Điểm 74,235 / 69,765 so với Route 76,633 / 72,941. Chỉ cắt ở 32 từ cũng đã xuống 74,247 / 69,898. Câu ghép không thắng đối chứng đồng xuất hiện 74,391 / 69,917. Trên nhóm có tên thật ngoài top 32, cắt từ làm mất 10,74 / 8,69 điểm. Phép đo cặp gần hạng trong adjacent.csv có điều kiện trên các cặp mà phương pháp phân biệt được bằng top 10 đã lưu và AP hai cột chênh hơn 20 điểm. Không suy rộng tỷ lệ này ra toàn bộ cặp.
