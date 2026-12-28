# P271 · Từ chỉ vật hay hình thức chữ viết?

Khóa trước thử nghiệm. Trên Ext-2 P270, 77,32% phần mất trong nhóm QPB không hòa, có đủ tên và ít nhất một ảnh đúng trong top 200 cần đến các cột khác để đảo hạng. Ví dụ trong P258 nhiều từ hiếm xuất hiện trên cả lớp khác nhau. Giả thuyết hẹp rằng các tọa độ này không gợi một vật thể nhất quán. Nếu đúng thì có thể dự báo trước độ hữu ích của tọa độ bằng chính bộ mã hóa chữ. Không gán toàn bộ phần đảo hạng cho từ nhiễu vì nhiều từ có thể là đồng nghĩa hoặc tên chi tiết hơn.

Trong cùng 32.875 token CLIP, xét câu gốc drawing A(w) và câu đối chứng đổi riêng kiểu đối tượng ở hai câu cùng độ dài, the object w và the word w. Đặt d(w)=cos(A(w),T_object(w))−cos(A(w),T_word(w)). Một tọa độ chỉ có quyền đại diện đối tượng khi d(w)>0. Chỉ thay không gian từ của sketch, giữ photo độc lập nguyên vẹn để loại nhiễu đổi mẫu số. Không dùng bất kỳ tên lớp nào, không sửa RGB, không dùng ảnh chứa chữ tổng hợp. Đối chứng dùng số lượng tương đương hoán vị, phần bù, chỉ thay photo, thay cả hai. Duy nhất một tích vô hướng. Nếu tín hiệu đồng loạt một chiều, hoặc không tăng ít nhất 1,5 cả hai split, hoặc CI lớp không dương và không thắng tráo, loại. Không chọn lại mức cắt. Rủi ro novelty của lọc từ rất lớn. Cần bằng chứng trực tiếp trước khi phát biểu về khả năng dùng chữ của CLIP.


## Đánh giá

Loại. Giữ 11.007/32.875 từ làm mất 13,26 và 12,19 điểm. Chênh lệch so với bộ lọc xáo trộn có CI95 chứa 0. Không suy ra CLIP đã đọc chữ trong ảnh. Hai lỗi khởi động do padding và khởi tạo cuDNN được sửa trước khi chấm.
