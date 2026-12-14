# Vì sao một query cố định vẫn đọc đúng vùng?

Ở [mốc đầu tiên](../last-query-specificity/README.md) trước khi CLS tiếp xúc với các patch, CLS là hằng số học sẵn. Gọi h₀ là đầu ra ln_pre tại CLS, β và γ là offset và gain của LayerNorm ngay trước attention 12. Lấy h₀ sau khi trừ trung bình và chia độ lệch chuẩn có ε, gọi kết quả là u₀. Query cố định bằng tổng ba số hạng.

- B = b_Q, bias của phép tạo query.
- O = W_Q β, phần offset của LayerNorm.
- T = W_Q (γ ⊙ u₀), phần phụ thuộc CLS ban đầu và vị trí của nó.

Sai số khôi phục lớn nhất dưới 0,000001. Với patch i ở head h, logit tỷ lệ với tích vô hướng của query cố định và key kᵢ của ảnh. Vì kᵢ thay đổi, trọng số theo vị trí vẫn phụ thuộc ảnh. Chỉ thay thành phần query trong phép đọc patch cuối của CLIP. Giữ toàn bộ key, kể cả key CLS, và không cộng value của CLS vào thông điệp patch.

## Thí nghiệm tám tổ hợp

Cột đầu đo trực tiếp cosine trên thông điệp patch sau phép chiếu có gain. Không dùng dữ liệu mốc để tạo vector ở cột này. Cột sau chuẩn hóa từng đầu đọc theo cùng quy tắc với 4.096 photo seen. Đơn vị là mAP ảnh–ảnh Ext-1 / Ext-2.

| Thành phần | Cosine trực tiếp | Có chuẩn hóa theo mốc |
|---|---:|---:|
| 0, attention đều | 34,763 / 39,770 | 44,005 / 44,277 |
| B | 59,709 / 57,645 | 62,096 / 61,607 |
| O | 46,850 / 49,184 | 53,000 / 54,140 |
| T | 66,098 / 61,024 | 66,079 / 65,162 |
| B + O | 63,721 / 61,059 | 65,105 / 65,501 |
| B + T | 69,912 / 63,508 | 68,793 / 67,209 |
| O + T | 68,015 / 62,761 | 67,586 / 67,137 |
| B + O + T | 70,057 / 63,668 | 69,069 / 67,811 |
| Query gốc | 63,588 / 62,655 | 65,682 / 65,822 |
| Chặn thông điệp trước khi tạo query | 67,235 / 63,764 | 67,824 / 67,046 |

Trung bình trên cả sáu thứ tự thêm thành phần khi dùng mốc, B đóng góp +8,994 / +8,236, O đóng góp +3,843 / +4,466, T đóng góp +12,227 / +10,831. Các số này cộng thành chênh lệch so với attention đều. Hai vector B và T có cosine 0,466 trước khi nhân với key. Tuy nhiên, sau khi nhân với key và trừ trung bình theo 49 vị trí, từng thành phần này tạo ra logit có cosine trung bình trên 0,93 với logit đầy đủ ở cả hai miền. Phép nhân key có thể làm các hướng khác nhau trong không gian query tạo ra thứ tự patch tương tự nhau.

## Giữ hay phá quan hệ trọng số với vị trí

| Đối chứng từ query cố định | Cosine trực tiếp | Có chuẩn hóa theo mốc |
|---|---:|---:|
| Đảo dấu query | 8,422 / 13,411 | 11,380 / 14,311 |
| Đổi chỗ hai nửa của từng head | 47,782 / 52,526 | 51,131 / 55,472 |
| Đổi chỗ, khôi phục độ lệch chuẩn logit và tổng trọng số patch | 50,132 / 57,069 | 49,879 / 60,028 |
| Dời trọng số 24 vị trí trong 49 patch, giữ nguyên value | 11,889 / 18,007 | 17,652 / 22,025 |
| Giữ tổng trọng số từng head, chia đều cho 49 patch | 37,061 / 40,784 | 43,623 / 44,441 |
| Giữ tỷ lệ giữa patch, đặt tổng bằng 49/50 cho mọi head | 70,226 / 64,692 | 69,718 / 68,455 |

Đối chứng dời trọng số bảo toàn cả tập trọng số, tổng và entropy ở từng head. Khi có mốc, nó làm mất 51,417 [45,505, 57,089] / 45,786 [36,876, 54,333] điểm. Ngay cả khi khôi phục độ lệch chuẩn logit và tổng trọng số, đổi chỗ tọa độ query vẫn làm mất 19,190 / 7,783 điểm. Kết quả nhấn mạnh quan hệ với value ở đúng vị trí. Chưa có nhãn vùng để kết luận bản đồ này định vị được vật thể.

Hàng cuối đưa tổng về hằng số dương giống nhau ở mọi head. Hệ số ấy triệt tiêu khi chuẩn hóa vector. Cách tính tương đương về đại số là bỏ key CLS và chỉ softmax trên 49 patch. So với giữ tổng có điều kiện theo ảnh, chênh lệch +0,649 [0,032, 1,263] / +0,644 [−0,316, 1,611] điểm. Chưa chứng minh cách này cải thiện khi kết hợp với từ.

[CaiT](https://arxiv.org/pdf/2103.17239) tách quá trình cập nhật patch và gom thông tin vào CLS. Phụ lục B đã so sánh có và không có key CLS. [Scaling Vision Transformers](https://arxiv.org/pdf/2106.04560) so sánh CLS, trung bình và multihead attention pooling trong kiến trúc được huấn luyện. Ý tưởng dùng một query để gộp patch có tiền lệ rõ. Câu hỏi ở đây là có thể dùng trực tiếp hằng số đã học của CLIP đóng băng để cô lập bất lợi do cập nhật CLS ở hai miền đến mức nào.

[Ext-1](results/constant-sketchy_1.json) · [Ext-2](results/constant-sketchy_2.json) · [Phân rã](../../../tf_sbir/initial_query_controls.py) · [Chấm](../../../experiments/initial_query_controls/study.py). Hai T4 Kaggle, ViT-B/32 đóng băng, seed 42, 800 / 672 sketch, đủ 17.100 / 12.552 photo gồm mọi bản trùng. mAP@all / mAP@200. Khoảng 95% lấy mẫu lại theo lớp 5.000 lần, chưa điều chỉnh nhiều phép thử. Không dùng các đối chứng để chọn tổ hợp bias hay nhiệt độ.

```powershell
python -m experiments.initial_query_controls.verify
python -m pytest tests/test_initial_query_controls.py -q
```
