# Tách vị trí, số token và nội dung patch

[Đợt trước](STROKE_CUTS_RESULTS.md) mất gần 10 điểm khi đặt nguyên ảnh 224 trong canvas 256. Chưa được quy phần giảm này cho cắt nét. Thử nghiệm chẩn đoán giữ nguyên 49 mã conv1. Chọn lề trên và trái bằng 0, thêm một hàng và cột trắng bên phải và dưới. Cả 49 patch đều trùng khớp tuyệt đối với đầu vào P376 trước khi thêm mã vị trí.

So các trạng thái sau. A là 49 patch và vị trí gốc. B giữ nguyên các ảnh và thay bằng 49 vị trí đầu tương ứng ở góc trên trái của lưới nội suy 8 × 8. C thêm 15 patch trắng theo vị trí mới ở rìa nhưng giữ 49 vị trí cũ. D thêm cả 15 patch và nội suy các vị trí cũ. Kiểm tra D khớp với mã hóa ảnh đệm trực tiếp. Tách trung bình hai thứ tự can thiệp để xem tác dụng của thay vị trí hay thêm nền. Dịch thêm ba hướng lề trọn 32 pixel trên 8 × 8 với mã vị trí nội suy, vẫn không cắt đoạn giữa ô khác với ban đầu. So căn giữa lề 16 với trung bình cả bốn góc. Kiểm tra lại chiều ngược của can thiệp vị trí bằng cách thay mã các ô gốc bằng trung bình nội suy của bốn góc, giữ số lượng 49 token. Nếu hiệu ứng vị trí lớn, kiểm tra tiếp hướng thay đổi ảnh hưởng các sketch trắng như thế nào trước khi chọn giải pháp.

Chỉ có một sketch đầu vào. Photo B, từ điển CLIP và evaluator [như trước](DIRECT_GAP_PROTOCOL.md). Không dùng TU-Berlin. Không công nhận việc chọn góc theo mAP là phương pháp.
