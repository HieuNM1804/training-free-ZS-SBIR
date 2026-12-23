# Thông tin qua cổng QuickGELU ở block 11

**Dừng giả thuyết loại hiệp phương sai.** Phần C chiếm 28,68% biên phân lớp và 18,58% biên của cặp đảo hạng. Hiệu theo thứ tự lỗi trừ phân lớp bằng −10,10 điểm phần trăm [−25,71, +5,73]. Cận dưới không đạt điều kiện đã ghi trong [giao thức](covariance-protocol.md). Không thay đổi neuron hay chấm thử phương pháp mới từ phép phân rã này.

## Đọc kết quả

Mỗi neuron ghi một giá trị bằng tích giữa tín hiệu đầu vào u và độ mở g của cổng. Trong mỗi head, trung bình của tích gồm tích hai trung bình (M) và hiệp phương sai giữa u với g (C). Trọng số ở đây đã tính đến attention lẫn mẫu số LayerNorm. R là phần residual và các bias đầu ra. Do g tăng theo u, C trước phép chiếu không âm. Vector sau phép chiếu và tích vô hướng giữa hai ảnh vẫn có thể âm. Đây là lý do phải đi hết đường truyền đến cosine mới đo đóng góp.

| Biên từ thứ hạng gốc | Giá trị trung bình | R | M | C |
|---|---:|---:|---:|---:|
| Cosine với photo sai lớp | 0,120606 | 64,30% | 20,82% | 14,89% |
| Photo đúng lớp khác nguồn trừ photo sai lớp | 0,326570 | 60,65% | 10,67% | 28,68% |
| Nguồn trừ photo cùng lớp khác | 0,044896 | 61,85% | 9,05% | 29,10% |
| Sai trừ đúng trên cặp đảo, có trọng số tổn thất AP | 0,018007 | 56,69% | 24,74% | 18,58% |

Ở mỗi hàng, lấy tổng đóng góp trên mọi truy vấn chia tổng biên tương ứng. Ba tỷ phần đo đóng góp vào giá trị cosine có dấu. Không thể quy trực tiếp thành phần trăm AP mất. Với M, chênh lệch tỷ phần giữa lỗi và phân lớp là +14,06 điểm [−1,96, +29,33]. Đây là quan sát bổ sung không qua được kiểm tra dấu. Chưa có căn cứ xóa thành phần trung bình.

Sai số tái lập lớn nhất theo tọa độ là 3,28 × 10⁻⁷ trên sketch và 3,88 × 10⁻⁷ trên photo. Dùng đủ 14.179 truy vấn và 17.100 ảnh gốc. Đã kiểm tra tổng chín tích trên từng truy vấn với [phân rã theo head](cross-head.md). Bootstrap ghép cặp 5.000 lượt theo 25 lớp, seed 42, không điều chỉnh đa kiểm định.

[Đường truyền neuron qua attention](https://arxiv.org/abs/2406.04341) là ý tưởng đã công bố. Phần phân tích tại đây tách hiệp phương sai không gian sau khi tính đúng đóng góp của từng head cho truy hồi. Không suy ra quan hệ nhân quả từ phân rã vì attention, LayerNorm và chuẩn đầu ra có thể thay đổi khi can thiệp trực tiếp.

[Xem bảng có khoảng tin cậy](covariance.csv) · [Tách vector](../../../experiments/ext1_visual_error_audit/covariance.py) · [Tính chín tích](../../../experiments/ext1_visual_error_audit/covariance_scores.py) · [Kiểm tra trên CPU](../../../experiments/ext1_visual_error_audit/covariance_report.py) · [Thông tin tái lập](results/gate-covariance.json)
