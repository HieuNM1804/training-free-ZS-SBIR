# Patch có AP tốt thay đổi ảnh nào?

[Khả năng nhận cá thể giảm](SHAPE_TRACE_RESULTS.md). Chọn patch bằng nhãn nửa A, đối chiếu patch gần FP và FP ở B. Đảo chiều. Tính trọng số đều khi hòa. Mỗi nguồn một phiếu.

Chuyển điểm ảnh đúng rồi ảnh sai và ngược lại, chia đều tương tác theo [Shapley](https://proceedings.neurips.cc/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html). Đo trên cosine gốc và sau trừ trung bình từng bảng điểm trên nửa B. Phép trừ chỉ để kiểm tra diễn giải, không suy luận. Đo thêm thay đổi biên trung bình trước đối thủ có cosine trung bình cao nhất ở A và các lớp khác.

Chỉ gán vai trò chính nếu cùng phía thắng ở hai thang điểm trên cả hai split. Hậu kiểm có nhãn.
