# Neo text cho partition: tăng Ext-1 nhưng thất bại ở Ext-2

Đối chứng Bayesian clustering novelty thấp, không phải contribution. Mỗi node được giải thích bằng một trong 601 text prototype đóng băng, tích phân hữu hạn qua concept và suy luận MAP cut trên cây FINCH cố định. Không gradient, training, fit tâm cụm hay cập nhật CLIP.

| Pilot 768 query | Ext-1 mAP | Ext-2 mAP@200 | TU mAP |
|---|---:|---:|---:|
| Semantic | 74,054 | 74,645 | 72,019 |
| FINCH level0 | 77,898 | 77,323 | 76,083 |
| Text-anchored MAP cut | 82,862 | 50,603 | 75,954 |
| Hoán vị quan sát trước chọn cut | 74,054 | 74,645 | 72,019 |

Số nhóm sketch/photo được chọn: 39/36,16/28,41/40. Hoán vị chọn một nhóm ở cả hai miền nên native tie-breaking trả về baseline. Không chọn riêng Ext-1 để báo cáo thành công: cấu hình cố định thất bại rõ trên Ext-2 và chưa vượt FINCH level0 ở TU. Kết quả chưa chứng minh được phân hoạch riêng ở hai miền có mức trừu tượng tương ứng.

Đã kiểm tra tích phân finite mixture, MAP và tổng evidence bằng liệt kê5 cuts của fixture có singleton leaves. Tính bất biến khi cộng offset theo từng ảnh khớp dưới8,89e-16. Mọi AP/precision được replay với evaluator gốc trong2e-6; baseline/level0 khớp archive trước. Hash nguồn khớp manifest. Tất cả tính toán chạy Kaggle offline hai T4.

Dừng adaptation này, không sweep prior hoặc nhiệt độ để khắc phục riêng dataset. Một cơ chế mới cần lập luận xác suất hoặc nhận dạng xuyên miền độc lập hơn; kết quả này chưa đáp ứng yêu cầu novelty và hiệu năng.

[Protocol](TEXT_ANCHORED_PARTITION_PROTOCOL.md) · [Verification](results/text-anchored-partition/remote-snapshot/verification.json). SHA-256 archive: `2bd55fc5d4700efacc361b0fbf2cd76221417fc6d9a5fd4769eb621b8bb62947`.
