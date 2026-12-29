# P616–P622 · Thành phần patch vuông góc với hướng ảnh

Dùng lại fixed-prefix (FP) và 49 đóng góp patch. Tập tham chiếu có 83 lớp tách khỏi hai tập phát triển, 16 photo mỗi lớp, 2 sketch mỗi photo. Không suy ra mAP Sketchy từ tập này. Điểm của từng cặp độc lập. Chỉ số ảnh nguồn chỉ dùng sau khi xếp hạng.

## Chẩn đoán

Trong cặp sketch cùng nguồn, bản nhạy hơn với việc bỏ một patch có AP thấp hơn trung bình 4,59 điểm [−6,74, −2,38]. Xóa patch ảnh hưởng mạnh nhất tiếp tục gây hại. Không đủ bằng chứng để coi patch đó là nhiễu. Xem [P616](results.csv), [P617](results617.csv), [P618](results618.csv), [P619](results619.csv) và [P620](results620.csv).

[P621](results621.csv) ghép photo đúng khác nguồn với hai photo sai kẹp hai phía theo cosine. Trong sai số 0,005 ghép được 18.768/39.840 cặp đúng, 2.260 sketch. Chênh tỷ lệ năng lượng dọc hướng sketch là +0,00495 [0,00359, 0,00641], dương ở 66/83 lớp. Đối chứng xoay gần 0. Với sai số 0,00125 còn +0,00412. Đây là chênh năng lượng có điều kiện.

## Kiểm tra mAP@all trên tập tham chiếu

Gọi q, g là sketch và photo đơn vị. Chiếu 49 đóng góp photo lên mặt phẳng vuông góc với g, xếp thành R rồi chuẩn hóa Frobenius. Tối đa hóa tích vô hướng của q với a g + Rᵀb khi a ≥ 0, a² + ‖b‖² ≤ 1. Theo Cauchy–Schwarz, bình phương cực đại là max(0,qᵀg)² + ‖Rq‖². Một phép đo trực tiếp, không học trọng số. Đối chứng ngẫu nhiên hoán vị kèm đổi dấu chiều rồi chiếu và chuẩn hóa lại, không bảo toàn chính xác phổ.

| Phép đo | Đủ 1.328 photo | Chỉ xét khác nguồn sau chấm |
|---|---:|---:|
| FP | 49,140 | 48,126 |
| Trục dương | 49,140 | 48,126 |
| Patch photo | 49,958 | 48,909 |
| Xoay ngẫu nhiên | 49,116 | 48,106 |
| Patch sketch | 49,329 | 48,335 |

So với FP, tăng +0,818 [0,403, 1,247] và +0,783 [0,358, 1,218]. Chênh photo so với sketch ở cột cuối vẫn chứa 0. Bootstrap cặp theo lớp 10.000 lần, seed 42. Loại do dưới +2 theo [kế hoạch](p622.md). Chưa kiểm định độc lập. Chạy `python -B test622.py` để tái lập [bảng](results622.csv) từ hai tệp NPZ. [Mã GPU](ab622.py).
