# Patch tốt giữ bằng chứng gì về cá thể?

[FP tìm ảnh nguồn](SOURCE_TEST_RESULTS.md) tốt hơn P376. Kiểm tra patch có AP lớp cao trên [photo mở rộng](PATCH_TRANSFER_RESULTS.md) có đồng thời giữ đúng cá thể và cấu trúc không gian hay không. Không gọi khả năng nhận ID là bằng chứng hình dạng.

Chọn patch tốt trên nửa A, chấm AP ở B rồi đảo chiều. Đo R@1, R@10, AUC của patch đó khi tìm đúng ảnh nguồn trong 100 photo cùng lớp. Theo [CVPR 2007](https://www.wisdom.weizmann.ac.il/~vision/SelfSimilarities.html), đối chiếu quan hệ giữa patch được chọn và 48 vị trí khác giữa sketch và photo. So đúng nguồn, nguồn khác cùng lớp, tráo vị trí và patch gần FP. Chỉ giữ giả thuyết nếu hơn patch gần FP ở cả hai phép so. Hậu kiểm có nhãn.
