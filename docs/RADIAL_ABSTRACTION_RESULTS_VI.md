# Radial geometry nhận ra khác biệt miền nhưng chưa giúp nhận dạng nguồn

Đối chứng lấy từ zero-shot Radial Embeddings của [Alper và Averbuch-Elor, ECCV2024](https://arxiv.org/abs/2407.08521), không dùng phần fine-tuning. Toàn bộ 14.179/12.694 sketch có ảnh nguồn xác định bằng tên tệp; không có claim về TU vì TU không có cặp nguồn tương ứng này. Nhãn chỉ tạo đối chứng cùng/khác lớp.

Với gốc là embedding text của chuỗi rỗng, sketch gần gốc hơn ảnh nguồn ở 91,826%/89,649% cặp. Tuy nhiên, quan hệ góc không tăng khả năng nhận diện nguồn một cách nhất quán:

| Chọn nguồn thật thay đối chứng | Ext-1 | Ext-2 |
|---|---:|---:|
| Cosine, ảnh khác cùng lớp | 57,395% | 52,655% |
| Radial empty-root, ảnh khác cùng lớp | 55,871% | 50,741% |
| Cosine, ảnh khác lớp | 82,262% | 80,195% |
| Radial empty-root, ảnh khác lớp | 82,601% | 80,077% |

Gốc từ câu `a photo of an object.` cũng cho sketch gần gốc hơn ở 84,992%/86,190%, nhưng quan hệ nguồn còn yếu hơn. Gốc zero cho bán kính bằng nhau và điểm góc là một hàm đơn điệu của cosine, đúng như đồng nhất thức đã kiểm tra. Kết quả flip được lưu riêng; không chọn view tốt nhất theo kết quả.

Đây là win-rate theo cặp, không phải mAP. Chưa đủ bằng chứng rằng chiều radial đo mức trừu tượng hữu ích cho SBIR thay vì một thành phần khác biệt miền. Không phát triển score radial thành method mới hoặc tinh chỉnh root để tăng điểm.

Tất cả phép tính chạy Kaggle offline hai T4, không gradient/training. Empty tokenization đúng start/end/padding; hash CLIP trước/sau bất biến. Công thức vector được kiểm tra lại bằng khai triển tích vô hướng FP64, sai lệch tối đa 5,216e-7. Tên ảnh nguồn, nhãn và đối chứng khác nguồn được kiểm tra trên mọi cặp. Lưu toàn bộ per-pair tensors và danh sách path nén.

[Protocol](RADIAL_ABSTRACTION_PROTOCOL.md) · [Kiểm chứng](results/radial-abstraction/remote-snapshot/verification.json). SHA-256 archive: `4bf3e8a0d2ded016bed0ee44b396da7a879eb668f2c7d0d3872c3bd14475bdd8`.
