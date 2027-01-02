# Đóng góp của patch sketch được photo xác nhận

[Đo liền hạng](BILATERAL_RESULTS.md) gợi ý hiệu ứng bỏ patch sketch có cùng dấu ở hai dải hạng. Dùng [khớp hai chiều](https://openaccess.thecvf.com/content_cvpr_2015/papers/Dekel_Best-Buddies_Similarity_for_2015_CVPR_paper.pdf) chọn tập M theo cosine giữa 49 patch mỗi ảnh. Hòa lấy chỉ số đầu.

Với S là FP, Sᵢ bỏ vị trí i ở đầu đọc sketch cuối, chấm S + (48/49) ∑ᵢ∈M (S−Sᵢ). Hệ số theo [jackknife](https://www.microsoft.com/en-us/research/wp-content/uploads/2018/04/On-Importance-weighted-Autoencoders-and-Jackknife-Variational-Inference.pdf) trên 49 vị trí, đặt hiệu chưa xác nhận bằng 0. Patch phụ thuộc nhau, không giả định khử được bias.

[Điều kiện](GOAL.md). Toàn gallery, so FP, cả 49 vị trí, dịch vòng M một ô, đổi phía và đếm cặp. Dừng nếu dưới +5 hoặc không hơn đối chứng.
