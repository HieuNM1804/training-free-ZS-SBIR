# Xoay phần thông điệp giữ nguyên hai đầu ra của CLIP

**Câu hỏi.** Nếu cố định hai vector toàn ảnh, mọi điểm từ ở hai đầu và mọi tích vô hướng giữa các đóng góp patch, hướng nào còn mang thông tin về sketch? [Tráo tên](../conditional-spatial-axis/vote.md) không đủ để trả lời. Phép tráo vẫn giữ nguyên tập hướng của cả từ điển. Sau đây là một phép thay đổi đồng thời toàn bộ 49 vector, có kỳ vọng giải tích.

## Cái gì xoay, cái gì giữ nguyên?

Xét từng photo riêng. Gọi u₀ là đầu ra CLIP khi chặn thông điệp patch cuối tới CLS, u₁ là đầu ra gốc. 49 vector δᵢ sau [phân rã chuẩn hóa](../sketched-word-switch/plane.md) có tổng bằng u₁ − u₀ tới sai số số học. Lấy U là mặt phẳng sinh bởi u₀, u₁.

- Trên U, phép biến đổi là đồng nhất. Trên 510 chiều trực giao còn lại, dùng một phép xoay chung R phân bố đều theo độ đo Haar. Mọi δᵢ của cùng photo chịu cùng phép biến đổi. Không tìm góc tốt cho một truy vấn.
- Do R trực giao và cố định U, tổng δᵢ được giữ nguyên cùng mọi độ dài, tích vô hướng và hình chiếu lên U. Giữ cả hai đầu ra, các trọng số trùng từ và các thành phần khác của WG. Các hướng text cố định. Phép biến đổi chỉ can thiệp vào bản phân rã ở đầu ra, không thay pixel hoặc đường chạy của CLIP.
- Cơ sở B trên 49 vị trí dựng từ độ lớn và hai hình chiếu không đổi. Phần X trực giao hai đầu mút bị xoay. Viết F = BᵀX. Với hướng text cᵥ cố định, điểm theo trục khi xoay là bình phương của tích giữa x = Bᵀs và normalize(F R cᵥ). s là tương phản sketch. Dùng quy ước vector cột cho cᵥ, chiều xoay ngược cũng có cùng phân bố.

Đây là phép kiểm tra tính xác định của một phân rã. Không chứng minh có một ảnh RGB hợp lệ tạo được cùng các trạng thái trung gian sau xoay. Không học phép biến đổi. Kết quả xếp hạng bên dưới dùng công thức kỳ vọng, không lấy trung bình nhiều lần chạy CLIP.

## Từ nhóm phép xoay đến đối chứng chính xác

Vì F bằng 0 trên U, chỉ phần cᵥ trực giao U có tác dụng. Nếu phần đó khác 0, R đưa nó đến một điểm đều trên mặt cầu có cùng bán kính trong phần bù. Sau chuẩn hóa, bán kính triệt tiêu. Lấy một vector Gaussian đẳng hướng g trong 512 chiều cũng cho cùng phân bố hướng của Fg. Điểm ngẫu nhiên với mỗi từ có cùng kỳ vọng, dù các từ phụ thuộc nhau do dùng chung R.

```text
M₀ = E[(F g)(F g)ᵀ / ‖F g‖²]             J = xᵀ M₀ x
rᵥ = pᵥ yᵥ / W                           W = Σ pᵥ yᵥ
Tᵥ = (xᵀ normalize(F cᵥ))²               T = Σ rᵥ Tᵥ
E = ‖x‖²                                 D = T − J
A = (3T − E)/2                           A₀ = (3J − E)/2
A = A₀ + 3D/2
```

Vì r cố định và có tổng 1, trung bình có điều kiện của T đúng bằng J. Sử dụng [tích phân ba chiều](../conditional-spatial-axis/null.md) cho hiệp phương sai FFᵀ và trung bình 0. Không cần rút hướng hay gán từ trong bước tính J. Trên hai gallery W nhỏ nhất lần lượt là 1,07 × 10⁻⁵ và 1,83 × 10⁻⁵. Cả 601 hướng chiếu đều được kiểm tra qua vết của ma trận mômen trong bước mã hóa.

Tích phân theo nhóm là công cụ đã biết trong [học đặc trưng bất biến, NeurIPS 2015](https://papers.neurips.cc/paper_files/paper/2015/hash/6602294be910b1e3c4571bd98c4d5484-Abstract.html). Công thức mômen chuẩn hóa tại tâm 0 theo [Dürre, Tyler và Vogel](https://arxiv.org/pdf/1512.02863#page=3). [Phân rã CLIP theo văn bản](https://arxiv.org/abs/2310.05916) đã nghiên cứu đóng góp của patch và đầu attention. Điểm riêng cần thẩm định là chọn nhóm phép xoay cố định **đồng thời hai đầu mút và hình học của các đóng góp**, suy ra cùng mốc J cho mọi phân bố trùng từ cố định và kiểm tra giá trị riêng ngoài mốc này trong SBIR. Chưa khẳng định đây là kết quả đầu tiên.

## Kiểm tra số trên đóng góp thật

Chọn hai nguồn mỗi lớp bằng băm đường dẫn với seed 42. Có 50 / 42 nguồn và 271 / 270 bản vẽ. Với mỗi nguồn, phân tích F = L V, trong đó L là căn bậc hai dương của FFᵀ và ba hàng V trực chuẩn. Lấy khung trực chuẩn khác trong phần bù bằng trực chuẩn hóa ba vector Gaussian đẳng hướng sau phép chiếu. Ghép ba phản xạ Householder đưa V vào khung mới. Phản xạ thứ tư trực giao với khung đích và U giữ khung đích và làm định thức bằng +1. Áp phép xoay đó trực tiếp vào cả 49 đóng góp. Đây là một phép mở rộng từ khung sang toàn bộ không gian để kiểm tra bất biến. Tích phân chỉ cần phân bố đều của khung.

Sai số lớn nhất về ma trận tích vô hướng dưới 4,2 × 10⁻¹⁷. Sai số tổng đóng góp dưới 3,4 × 10⁻⁸, do tổng ban đầu cũng chỉ xấp xỉ u₁ − u₀. Sai lệch cực đại của các tọa độ trục khi mã hóa lại ở lô khác là 0,000285. Với mỗi photo, rút 4.096 khung độc lập, dùng chung một khung cho mọi từ và mọi bản vẽ của photo ở mỗi lần rút. Sai số tuyệt đối trung bình giữa mô phỏng T và J là 0,00103 / 0,00100, lớn nhất 0,00649 / 0,00526. Khi để mọi từ cùng trọng số, sai số trung bình 0,000178 / 0,000120. Đây là kiểm tra số, không tính các bản vẽ dùng chung khung là các thử nghiệm độc lập.

Chạy đầu ở `163ac08f` dừng khi thư viện CUDA không hỗ trợ phép giải hệ tuyến tính trên T4. [Mã sửa ở 050624d5](../../../tf_sbir/endpoint_joint_rotation.py) tái sử dụng ba trị riêng dương để nhân với nghịch đảo của L. Không thay đổi chọn mẫu, thiết kế hoặc công thức.

## Phần dự đoán được từ hình học và phần gắn với hướng thật

Toàn bộ 14.179 / 12.694 sketch, 17.100 / 12.552 photo. Mỗi ảnh được mã hóa độc lập, mọi dòng trùng lặp được giữ. Thước đo chính trong bảng này là xác suất ảnh mẫu thắng một trong 99 ảnh nguồn khác của cùng lớp. Cột cuối so với tất cả photo khác cùng lớp. Hòa được tính nửa điểm.

| Điểm | Thắng nguồn (%) | Thắng trong lớp (%) |
|---|---:|---:|
| T trước khi trừ bất kỳ mốc nào | 66,506 / 66,728 | 68,602 / 68,406 |
| A, so với hai trục vuông góc | 59,302 / 60,437 | 62,366 / 63,553 |
| A₀, trung bình xoay | 59,514 / 60,790 | 63,713 / 65,146 |
| D, dư sau xoay | 57,481 / 58,321 | 59,353 / 60,291 |
| D khi tráo hướng từ | 51,608 / 48,842 | 52,460 / 48,942 |
| Từ điển đều trừ J | 49,769 / 49,067 | 50,983 / 49,843 |
| Dᵧ, thay r bằng y | 57,030 / 57,661 | 58,937 / 59,612 |
| D − Dᵧ | 55,123 / 55,682 | 55,729 / 56,852 |

**Ba dự đoán chẩn đoán đạt.** Trên cặp nguồn thật, A cao hơn A₀ trung bình 0,04732 [0,03487, 0,06009] / 0,04983 [0,03751, 0,06270]. Khi so với 99 đối thủ, D hơn mức ngẫu nhiên 7,481 [5,459, 9,495] / 8,321 [5,929, 10,668] điểm phần trăm. Lợi thế so với tráo hướng là 5,873 / 9,479 điểm. D − Dᵧ giữ 68,47% / 68,28% lợi thế trên 50% của D. Đây là tỷ số hai chỉ số xếp hạng, không phải tỷ lệ năng lượng.

**Không có cộng tính của hạng.** Xét biên điểm trung bình giữa nguồn và đối thủ, D − Dᵧ chỉ đóng góp 0,00297 / 0,00320 trong tổng 0,01942 / 0,01914 của D. Hai kết quả về hạng và về biên trả lời hai câu hỏi khác nhau. Trung bình của A trên cặp thật lớn hơn nhưng A xếp đúng ít hơn A₀ trên cả hai split.

## Thử nghiệm đưa D vào truy hồi

Ứng viên WG(1 + D) thay trục thật bằng phần dư so với chính ảnh đó khi chưa biết hướng. D thuộc [−E,E] và E ≤ 1 nên hệ số không âm. Trên cùng pilot có 32 sketch mỗi lớp, tỷ lệ thắng trong lớp tăng 0,650 [0,228, 1,099] / 1,301 [0,730, 1,933] điểm phần trăm. Mọi điểm lớp trong bảng dùng gallery đầy đủ. Không dùng xoay lấy mẫu hoặc đổi tên thích nghi.

| Điểm | mAP | Thắng trong lớp (%) | Lượt trúng nguồn top 10 |
|---|---:|---:|---:|
| WG | 77,124 / 76,354 | 62,418 / 60,703 | 23 / 21 |
| WG(1 + A) | 76,998 / 76,203 | 63,982 / 63,632 | 49 / 40 |
| WG(1 + A₀) | 77,125 / 76,397 | 63,477 / 62,453 | 34 / 37 |
| WG(1 + D) | 77,066 / 76,262 | 63,068 / 62,005 | 33 / 25 |
| WG(1 − D) | 77,114 / 76,239 | 60,820 / 58,845 | 21 / 25 |
| WG(1 + Dᵧ) | 77,068 / 76,279 | 62,985 / 61,831 | 34 / 25 |
| WG(1 + D) sau tráo hướng từ | 77,108 / 76,346 | 62,138 / 60,088 | 33 / 28 |
| WG(1 + D − Dᵧ) | 77,122 / 76,328 | 62,527 / 60,919 | 22 / 20 |

**Dừng ứng viên.** Chênh lệch mAP của WG(1 + D) so với WG là −0,057 [−0,113, −0,011] / −0,093 [−0,257, 0,056]. Trung bình đều −0,075. Không đạt điều kiện trên AP so với WG, A₀ và tráo hướng, nên không chạy toàn bộ AP và TU. Đầy đủ trên hai split ở đây chỉ áp dụng cho các chỉ số chẩn đoán. Các khoảng 95% lấy mẫu lại theo lớp, chưa hiệu chỉnh lựa chọn. [Kiểm tra ghép chéo](pairs.md) tách phần ưu tiên photo khỏi ghép đúng ảnh nguồn và kiểm tra bản vẽ lại cùng nguồn.

## Tái lập

Mã chấm ở `2ff873e5`, [nghiên cứu](../../../experiments/endpoint_rotation_average/study.py) · [kiểm tra trực tiếp](../../../experiments/endpoint_rotation_average/integral.py) · [tệp số và mã băm](results). Thiết lập như [lượt đối chứng trước](../conditional-spatial-axis/README.md). Khi chạy từ đầu, tạo chỉ mục bằng `experiments.spatial_evidence_crossover.encode` và mômen bằng `experiments.conditional_spatial_axis.null_capture` trong hai thư mục Kaggle tương ứng trước khi chấm. Mỗi chương trình chạy theo split với hai đối số tên split và commit. Có thể kiểm tra kết quả đã lưu bằng các lệnh sau.

```text
python -m pytest tests/test_endpoint_rotation_average.py -q
python -m experiments.endpoint_rotation_average.verify
python -m experiments.endpoint_rotation_average.verify_integral
```
