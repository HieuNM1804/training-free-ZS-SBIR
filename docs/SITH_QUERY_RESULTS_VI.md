# SITH query-task control: novelty thấp, không qua tiêu chí phát triển

Mục tiêu method mới và +4–5 mAP chưa đạt. Bản thích nghi SITH dùng 16 từ do sketch đề cử giảm 0,560/0,976 mAP trên hai pilot; không tốt hơn đối chứng hoán đổi hệ số giữa các hướng. Không tiếp tục dò layer, độ thưa hoặc tham số gate của cấu hình này.

| Cấu hình | Ext-1 delta mAP | Ext-2 delta mAP |
|---|---:|---:|
| Native FP32 / identity gain | +0,005 | -0,013 |
| Pool toàn bộ 601 từ | -0,619 | -1,018 |
| Pool 16 từ của từng sketch | -0,560 | -0,976 |
| Hoán đổi hệ số trong từng head | -0,530 | -0,940 |

Baseline trên mẫu 768 sketch là 76,4591/71,6336 mAP, gallery đầy đủ 17.100/12.552 ảnh. CLIP ViT-B/32 đóng băng, FP32, tắt TF32, không gradient/training. Tất cả tính toán trên Kaggle offline hai T4. Không chấm TU-Berlin.

95,98%/95,62% hệ số query rơi ở sàn 0,8, trung bình 0,8025/0,8029. Điều chỉnh gần như là co đều các hướng hơn là sửa đặc thù theo semantic. Phân rã năm khái niệm có residual norm trung bình 0,972–0,977 với target chuẩn hóa. Vì vậy không thể diễn giải các hệ số này là mô tả tốt của circuit trong checkpoint đang dùng.

Sai số KKT trên các hệ số được chọn dưới 3,4e-16, cho thấy bài toán nhỏ đã giải đúng; nó không chứng minh bộ từ đủ biểu đạt target hoặc lựa chọn support là tối ưu toàn cục. Tái tạo VO qua QR/SVD có sai số tối đa 2,05e-6. Identity gain cho embedding và metric bằng native FP32. Hash trọng số trước/sau giữ nguyên. Đã kiểm tra mười hàng AP/precision/delta và checksum nguồn/tensor.

Bản thích nghi khác SITH gốc ở từ điển nhỏ, mean gallery, checkpoint và cách đề cử task bằng query thay tên lớp đích. Kết quả âm không bác bỏ toàn bộ SITH. Chỉ giữ như đối chứng novelty thấp. [Protocol](SITH_QUERY_PROTOCOL.md) · [Kiểm chứng](results/sith-query-task-control/remote-snapshot/verification.json) · [Nguồn gốc](https://github.com/frangente/SITH/tree/main/experiments/classification).

Archive SHA-256: `b2d7b842c0cb4d22a937eec13147212fccdbd9db2bec56e4beb4fedc00461330`. Những phép kiểm tra chỉ xác nhận số học, provenance và các bất biến đã nêu; không chứng minh novelty hay tính nhân quả.
