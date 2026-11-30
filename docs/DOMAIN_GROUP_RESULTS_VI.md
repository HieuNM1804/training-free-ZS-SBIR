# Nhóm đúng lớp giúp nhận diện tương ứng; tìm nhóm không nhãn vẫn chưa giải quyết

**Chẩn đoán dùng nhãn và toàn bộ tập query**, không phải method triển khai. Nhãn tạo nhóm ở từng miền, nhưng ánh xạ giữa nhóm được che bằng hoán vị seed137. Chỉ semantic trung bình của nhóm được dùng để suy ra tương ứng. Gallery được xếp ưu tiên bằng membership oracle nên mọi mAP dưới đây có thêm thông tin nhãn.

| Chẩn đoán | Ext-1 | Ext-2 | TU-Berlin |
|---|---:|---:|---:|
| Nhóm đúng với chọn độc lập | 24/25 | 20/21 | 27/30 |
| Nhóm đúng với Hungarian | 25/25 | 21/21 | 28/30 |
| Baseline mAP pilot | 74,054 | 74,645 | 72,019 |
| Oracle membership + chọn độc lập | 97,111 | 96,615 | 91,586 |
| Oracle membership + Hungarian | 100,000 | 100,000 | 95,283 |
| Oracle membership + ghép ngẫu nhiên | 24,525 | 0,000 | 26,310 |

TU còn đổi chỗ mug/cup. Kết quả chỉ cho thấy semantic của nhóm thật thường đủ để nhận diện tương ứng; không chứng minh nhóm có thể tìm từ dữ liệu không nhãn, không phải upper bound của mọi method và không cung cấp novelty cho Hungarian.

768 query mỗi benchmark, đầy đủ gallery; mọi query không nhãn trong tập được dùng để tính group means sau khi áp dụng partition oracle. Không gradient, training hay cập nhật CLIP. Tất cả tính toán trên Kaggle offline hai T4.

Đã kiểm tra AP từ thứ hạng bằng công thức độc lập và evaluator gốc; sai lệch dưới 2e-6. Baseline khớp archive trước trong cùng ngưỡng. Hash nguồn đã xác minh. Lượt đầu lỗi thứ tự đối số evaluator chưa có kết quả hợp lệ; log lỗi được giữ, lượt sửa hoàn tất và không nới ngưỡng kiểm chứng.

[Protocol](DOMAIN_GROUP_PROTOCOL.md) · [Kiểm chứng](results/domain-groups/remote-snapshot/verification.json). SHA-256 archive: `a77656ca65d4673ea48949fafcd1402278797c7144627b00cf2409366e391150`.
