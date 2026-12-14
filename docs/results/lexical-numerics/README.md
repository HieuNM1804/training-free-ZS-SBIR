# Xác suất từ cục bộ có bị mất chuẩn hóa?

Kiểm thử tổng hợp với hai hướng đối nhau cho thấy tổng khối lượng trước chuẩn hóa có thể nhỏ hơn ngưỡng eps của hàm chuẩn hóa L1, thậm chí làm tròn về 0 trong float32. Đây là giới hạn số học của cách nhân các số rất nhỏ trong [hàm cũ](../../../tf_sbir/local_agreement_retrieval.py). Kết quả tổng hợp dùng vector nhân tạo, không phải một ảnh trong benchmark.

Để kiểm tra, tính lại cùng biểu thức bằng logsumexp theo patch và softmax theo từ. Nếu mᵢ là khối lượng patch, pᵢ(w) là xác suất từ tại patch, Δ(w) là thay đổi logit do phản chiếu và b(w) là prior B1, log khối lượng của từ w trước chuẩn hóa là

```text
logsumexpᵢ(log mᵢ + ½ log pᵢ(w)) + ½ (Δ(w) + log b(w))
```

[Phiên bản tính trên log](../../../tf_sbir/stable_lexical.py) dùng log_softmax ngay từ logit, xử lý được trường hợp tổng hợp. [Bài kiểm thử](../../../tests/test_lexical_numerics.py) giữ cả trường hợp cực đoan và trường hợp khối lượng của một patch bằng 0.

## Trên toàn bộ sketch gốc

| Bộ | Số sketch | Sai lệch tổng xác suất lớn nhất | Chênh lệch lớn nhất ở một từ | Số lượt đổi từ đứng đầu |
|---|---:|---:|---:|---:|
| [Ext-1](results/numeric-sketchy_1.json) | 14.179 | 2,38 × 10⁻⁷ | 1,49 × 10⁻⁷ | 0 |
| [Ext-2](results/numeric-sketchy_2.json) | 12.694 | 2,38 × 10⁻⁷ | 1,79 × 10⁻⁷ | 0 |
| [TU](results/numeric-tuberlin.json) | 2.130 | 2,38 × 10⁻⁷ | 1,19 × 10⁻⁷ | 0 |

Mỗi ảnh trong cả bốn điều kiện đều có đủ 601 xác suất dương. Dưới phép phản chiếu gốc, cosine giữa hai đầu ra trước và sau phản chiếu luôn trên 0,967 ở các hàng đã đo. Không phát hiện mất chuẩn hóa trên các ảnh này. Đây là kiểm tra số học riêng của tín hiệu từ sketch đã khóa, không chấm retrieval mới trên TU, không sửa mã của cấu hình đã báo cáo. Không thể suy ra mọi ảnh bất kỳ đều an toàn với số học cũ.

[Thực nghiệm](../../../experiments/lexical_numerics/study.py) dùng cùng checkpoint, seed 42, T4 Kaggle. Kiểm tra các tệp bằng `python -m experiments.lexical_numerics.verify`.
