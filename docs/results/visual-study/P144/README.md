# P144 · Vai trò của ngữ cảnh trong QuickGELU, kế hoạch đã khóa

**Chưa có kết quả KD.** P143 đặt câu hỏi về cơ chế trước attention 11. P144 kiểm tra ngữ cảnh trong MLP 10 có nên điều khiển cổng trong khi giữ tín hiệu từ trước attention. Cùng checkpoint và đầu đọc FP. Xem [công thức, dự đoán và ngưỡng loại](plan.md), [tiền lệ](sources.md) và [khóa mã](manifest-locked.json).

Kiểm tra smoke.py với trọng số ngẫu nhiên trên CPU đã đạt. Khi đặt thông điệp attention 10 về 0, các cách tách trả lại cùng kết quả. Kiểm thử này không đánh giá chất lượng truy hồi. Bước tiếp theo là chạy gói đã khóa trên Ext‑1 với hai T4 offline qua launch.py --start, pull.py --watch và finish.py. Không dùng tập khác để lựa chọn.
