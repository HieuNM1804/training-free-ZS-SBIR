# Trạng thái đo phép xoay

**Đã khôi phục và xác minh hai split trên cùng phiên A100.** Xem [kết quả cuối](INK_GEOMETRY_RESULTS.md). Phần dưới ghi lại trạng thái lúc mất kết nối.

Lần đầu chạy [mã 454affb7](patchstudy/ink_geometry.py) trên A100 qua training-free.ipynb. Ngày 02/01/2027, VS Code ngắt liên kết với kernel Colab trong lúc kiểm tra kết quả đầu tiên. Trước khi mất liên kết, log Ext-1 in chênh mAP xóa thật trừ trung bình ba đối chứng xoay +0,9922 và chênh tuyến tính trừ đẳng hướng +0,7423. Chưa thu được JSON, SHA hoặc kết quả đối chiếu KD. Không dùng log một phần làm kết quả, không suy ra tiến trình phía Colab đã kết thúc.

Bộ nạp dự phòng [memory_views.py](patchstudy/memory_views.py) đọc đúng checkpoint và các ảnh cùng thứ tự trên GPU Windows qua training-free.ipynb. Đối chiếu SHA pixel từng split trước khi dùng, giữ đặc trưng trong bộ nhớ. Ưu tiên chuyển câu hỏi nghiên cứu sau khi đã quyết định dừng xóa nét. Nếu lấy lại được liên kết tới phiên A100, kiểm tra tiến trình và lấy kết quả gốc trước khi cân nhắc phát lại.
