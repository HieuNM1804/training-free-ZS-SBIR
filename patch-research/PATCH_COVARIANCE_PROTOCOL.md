# Có thêm thông tin chung ngoài hai vector FP?

Theo [ICLR 2024](https://openreview.net/pdf/8570a395fcdad9f81c89c604044a2406efb7dc7b.pdf), [TraceCLIP](https://arxiv.org/abs/2607.26107) và [ICCV 2015](https://openaccess.thecvf.com/content_iccv_2015/papers/Lin_Bilinear_CNN_Models_ICCV_2015_paper.pdf), tách FP thành 49 đóng góp theo attention từng head. Tổng phải khôi phục FP. Bỏ hình chiếu lên không gian sinh bởi hai vector FP của chính cặp. Đo cosine Frobenius giữa hai ma trận moment bậc hai còn lại.

Chẩn đoán theo [cặp liền hạng](BILATERAL_PROTOCOL.md) của FP và P376. Đối chứng xoay kênh một phía, value chưa nhân attention, chỉ bỏ FP riêng, patch một phía so FP phía kia. Ưu tiên phát triển khi tỷ lệ chọn đúng có cận dưới CI95 trên 50% và hơn đảo kênh ở cả hai dải hạng FP trên cả hai split. Điểm P376 kiểm tra chuyển giao. Chưa dùng để xếp hạng.
