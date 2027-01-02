# Photo khác sketch theo hướng patch đã thể hiện?

[Chẩn đoán](PATCH_COVARIANCE_RESULTS.md) gợi ý xét riêng sketch. Từ [phân rã CLIP](https://arxiv.org/abs/2607.26107) và [tái dựng ridge](https://arxiv.org/pdf/2012.01506), lấy A gồm 49 đóng góp vuông góc với FP sketch f, chuẩn Frobenius 1. Đặt d = FP photo − f. Chấm 1 − ½ minₓ (‖d−Aᵀx‖² + ‖x‖²/511). Phạt bằng năng lượng trung bình một chiều tiếp tuyến. Giải đóng, không huấn luyện. A bằng 0 khôi phục FP.

So FP, P376, thay A bằng value đã trừ tâm, xoay A quanh f giữ phổ, đổi vai ảnh. Chỉ phát triển nếu hơn FP ít nhất 5 điểm mỗi split, hơn đối chứng có CI95 ghép lớp dương. Mọi hạng dùng cùng công thức.
