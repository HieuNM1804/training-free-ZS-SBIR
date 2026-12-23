# Lỗi sửa riêng và lỗi sửa đồng thời

[Kế hoạch](single_ray-plan.md) · [Mã T4](../../../experiments/ext1_pair_replay/single_ray.py) · [Số liệu](single_ray.npz) · [Kiểm tra](../../../experiments/ext1_pair_replay/single_ray_report.py) · [Bootstrap](single_ray.txt)

Sketchy Ext‑1 phát triển. Kaggle T4, `research/ordinal-sketch-projection`, nền `e04f01ef40504c31c564b8cfdf6853175ac83488`. Chẩn đoán có nhãn trên 14.179 sketch, 17.100 photo. Mỗi hàng có 49 lựa chọn, tính bằng float64 và sắp ổn định theo chỉ mục. AP của F khi thay quy tắc phá hòa lệch tối đa 0,00372 điểm và trung bình tuyệt đối 0,000011 điểm so với đánh giá gốc. Không bỏ ảnh trùng.

| Họ hướng | Chi phí cũ có thể sửa riêng | Sửa nhiều nhất khi dùng chung | Phần không thể sửa cùng lúc [95%] | AP khi tối đa chi phí sửa | AP khi tối đa AP |
|---|---:|---:|---:|---:|---:|
| Tiền tố |22,370|16,701|5,669 [4,437, 7,022]|72,493|76,822|
| Patch riêng |30,663|25,365|5,298 [4,168, 6,487]|57,918|83,486|

So F, tối đa chi phí sửa bằng patch đơn làm giảm 11,241 [−20,610, −1,887] điểm. Nếu tối ưu AP có cho phép quay về F, oracle đạt 76,828 và 83,593. Đọc theo tiền tố dài 49 chỉ đạt 49,941. Các khoảng chênh ghép theo 25 lớp, 5.000 lần seed 42. Kết luận về xung đột chỉ áp dụng cho từng họ 49 hướng hữu hạn. Chưa loại trừ một tổ hợp liên tục sửa được nhiều hơn. [Chuyển vị trí giữa các bản vẽ](index_transfer.md).
