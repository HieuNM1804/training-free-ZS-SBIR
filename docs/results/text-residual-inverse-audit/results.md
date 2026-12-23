# Forward-only residual inversion chưa xác định duy nhất nội dung

Đã kiểm tra 601 danh từ công khai dưới hai template drawing và photo, qua đủ 12 MLP của text encoder CLIP ViT-B/32. Trọng số giữ nguyên, seed 42, inference_mode, hai T4. Các mức damping 1, 0,25 và 0,0625 chạy tới 200 bước. Đây là chẩn đoán trên trạng thái văn bản thật, chưa phải thí nghiệm SBIR.

Bộ giải có thể đạt residual đầu ra rất nhỏ nhưng khôi phục sai trạng thái đầu vào. Kiểm tra thêm chọn tối đa 64 trường hợp đầu tiên mỗi block thỏa residual FP32 dưới 1e-5 và khoảng cách đầu vào tương đối trên 0,1. Các block dùng chỉ số zero-based 1, 5, 11. Sau đó tính lại LayerNorm và MLP bằng FP64 thật, xây target từ trạng thái đầu vào gốc, và tinh chỉnh nghiệm thay thế thêm 100 bước.

| Block | Drawing, nghiệm khác với residual < 1e-9 | Photo, nghiệm khác với residual < 1e-9 |
|---|---:|---:|
| 1 | 58/64 | 53/64 |
| 5 | 63/64 | 49/64 |
| 11 | 64/64 | 64/64 |

Ở block cuối, khoảng cách tương đối nhỏ nhất giữa nghiệm thay thế và trạng thái gốc là 0,565 với drawing và 0,797 với photo. Residual tương đối tối đa sau tinh chỉnh là 9,03e-15 và 8,96e-12 tương ứng. Những ví dụ được chọn theo điều kiện lỗi nên các tỷ lệ này không ước lượng tần suất toàn bộ 601 câu.

Các trạng thái khác nhau có thể nằm ngoài tập trạng thái sinh bởi câu hợp lệ. Kết quả là bằng chứng số về tính mơ hồ của phép nghịch đảo không ràng buộc, chưa chứng minh encoder mất thông tin trên mọi câu hợp lệ hoặc không khả nghịch theo nghĩa toán học chính xác. Nó cho thấy residual nhỏ chưa đủ để xác nhận nội dung được khôi phục đúng. Chưa triển khai chuyển miền bằng phép nghịch đảo này.

Nguyên lý fixed-point inversion tham khảo Invertible Residual Networks. Paper áp điều kiện để bảo đảm contraction, còn CLIP đang dùng không được huấn luyện dưới các điều kiện đó. [ICML 2019](https://proceedings.mlr.press/v97/behrmann19a.html)

[Giao thức](protocol.md) · [Mã kiểm tra](audit.py) · [Xác minh FP64](roots.py) · [Trạng thái và log](full-results.zip)
