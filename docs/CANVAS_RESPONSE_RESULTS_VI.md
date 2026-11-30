# Reference-state propagation chỉ tái biểu diễn encoder gốc

Kiểm tra trên bốn sketch có path cố định và canvas trắng, chạy toàn bộ12 block visual của CLIP B/32 trên Kaggle offline. Công thức lan truyền sai khác cộng lại trạng thái tham chiếu khớp hidden state gốc với sai lệch tối đa1,908e-5; đầu ra normalized khớp dưới2,627e-7. Đây là kiểm chứng số cho đồng nhất thức đại số, không phải phép đo retrieval.

Hash tham số CLIP trước/sau bất biến, gradient tắt. Hash nguồn khớp manifest. Vì d_l=h_l−a_l ở mọi tầng, cách lan truyền này không tự tạo một cơ chế mới. Không chạy sweep mAP, không đưa phép trừ vector đơn thuần vào method được đề xuất.

Posterior của canvas trắng/xám/đen không đều, entropy lần lượt6,158/6,088/5,922; top words được lưu trong JSON. Quan sát đó chưa chứng minh canvas gây ra lỗi của sketch thật và không đủ để biện minh một phép calibration. Đọc riêng trạng thái sai khác qua normalization phi tuyến là can thiệp khác, cần giả thuyết độc lập trước khi thử.

[Lập luận và protocol](CANVAS_RESPONSE_ALGEBRA.md) · [Kiểm chứng](results/canvas-response/remote-snapshot/verification.json). Archive SHA-256: `9eae0685f6066d7c9e96e56d53e893800dbd370a44bb5c9bdb7e929d3afe959f`.
