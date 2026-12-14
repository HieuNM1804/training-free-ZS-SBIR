# Khi nào hai ảnh có thể dùng chung một từ?

**Kết quả.** Can thiệp vào xác suất trùng từ giúp truy hồi ảnh mẫu trên cả hai split Sketchy. Bằng chứng về mức tăng mAP so với [cấu hình đã khóa](../static-patch-read/README.md) còn yếu. Một đối chứng đơn giản hơn tìm được nhiều ảnh mẫu hơn đáng kể. Vì vậy kết quả này phù hợp để nghiên cứu sự khác biệt giữa nhận dạng lớp và phân biệt cá thể.

## Câu hỏi và hai giả thuyết

Bộ lọc cố định tăng mAP, song [ảnh mẫu vẫn dễ thua một photo cùng lớp](../redistribution-text-transfer/rank-audit.md). Một sketch vẽ theo photo có thể giữ quan hệ giữa các phần dù không giữ màu hoặc chất liệu. Liệu sự tương ứng đó có làm hai mô tả từ vựng phụ thuộc nhau? Mỗi ảnh giữ nguyên phân bố trên 601 từ. Không dùng từ do người đánh giá gán, ghép lại lớp hay thay đổi xác suất biên.

Ký hiệu p và r là các phân bố từ cục bộ của sketch và photo. Tích vô hướng W = Σᵢ pᵢ rᵢ là xác suất hai lần rút độc lập cho cùng từ. Với hai biên cố định, xác suất cùng từ cao nhất H = Σᵢ min(pᵢ,rᵢ). Mỗi ô chéo bị chặn bởi cả hai biên. Đặt hᵢ = min(pᵢ,rᵢ) trên đường chéo, phần dư có thể ghép bằng tích ngoài (p−h)(r−h)ᵀ/(1−H) vì các chỉ số mang khối lượng dư không giao nhau. Nếu H = 1 chỉ cần đường chéo. H đã có trong [histogram intersection](https://www.cs.utexas.edu/~dana/Swain1.pdf) và [lý thuyết coupling](https://people.math.wisc.edu/~roch/mdp/roch-mdp-chap4.pdf).

Dùng [biểu diễn quan hệ](../relation-origin/README.md) đơn vị giữa 49 patch của mỗi ảnh sau khi loại hiệu ứng cộng của từng vị trí và độ dịch chuyển. Đọc sketch ngay sau ln_pre và photo sau block 8. Gọi ρ là cosine giữa hai vector 1.176 chiều. Chiếu vector thứ nhất lên tia không âm sinh bởi vector thứ hai cho phần năng lượng giải thích κ = max(ρ, 0)². Dùng κ làm đại lượng thay cho mức phụ thuộc là **giả thuyết**. Chưa kiểm định hiệu chuẩn xác suất.

1. [Giả thuyết ban đầu](../../../experiments/structure_conditioned_agreement/study.py) cho tỉ lệ κ **trên mọi cặp lần rút** thuộc cơ chế ghép tối đa. Xác suất trùng từ là I = (1−κ)W + κH. Khi W rất nhỏ, I/W có thể rất lớn.
2. [Sửa sau pilot thất bại](../../../experiments/structure_conditioned_agreement/posterior.py) cho tỉ lệ κ **trong các lần đã trùng từ** thuộc cơ chế ghép tối đa. Nếu tỉ lệ ban đầu là α, ta có αH = κJ và (1−α)W = (1−κ)J. Do đó J = W/(1−κ+κW/H), α = κJ/H. Khi H = 0 trả 0. Với W dương, W ≤ J ≤ I ≤ H và J/W ≤ 1/(1−κ) khi κ < 1. Cận này chỉ áp dụng cho hệ số từ vựng. Thừa số hình học có thể âm.

Phần đề xuất là liên hệ năng lượng cấu trúc với tỉ lệ trong nhóm đã trùng từ và thử hệ quả bằng can thiệp. Sử dụng Bayes, phép chiếu và ghép tối đa đều là toán học đã biết. Giữ nguyên G = ((T + V)/2) exp(−D) từ [nhánh trước](../static-patch-read/README.md). Thay W bằng J trong WG. Suy luận tính trực tiếp JG, không lấy mẫu ngẫu nhiên. B1 mạnh dùng k = 601 và β = 30 đã chọn trên Sketchy. Phương pháp giữ β = 10 cho prior, β = 30 cho vector text, k = 601, một prompt mỗi miền và 4.096 photo seen không nhãn. Không dò tham số mới.

## Thử nghiệm và điều kiện chuyển bước

Mỗi pilot gồm 32 sketch mỗi lớp, 800 và 672 truy vấn, trên gallery đầy đủ. Ở pilot đầu, I làm tăng tỉ số giữa trung bình hệ số mới và trung bình W trên ảnh mẫu thêm 9,87% / 14,03%, còn trên photo khác lớp tăng 63,06% / 42,86%. Số ảnh mẫu vào top 10 tăng từ 23 / 21 lên 61 / 62. Số truy vấn không trúng lớp nào trong cửa sổ precision giảm từ 58 / 35 còn 35 / 18. Nhưng mAP giảm từ 77,124 / 76,355 còn 75,562 / 74,883 nên I dừng ở vai trò đối chứng. Với J, tỉ lệ tăng ở photo khác lớp chỉ còn 1,30% / 1,34%. J đạt 77,121 / 76,335 và 36 / 36 lần vào top 10. Cả hai pilot tái sử dụng cùng truy vấn.

Trước khi chạy J, tiêu chí mở rộng là mỗi mAP pilot đạt 75, trung bình đều vượt đối chứng Gaussian và trung bình tỉ lệ trúng mẫu vượt cả W và đảo độ sâu. Trước TU cần mỗi mAP đầy đủ vượt 75, hơn B1 ít nhất 5 điểm, số trúng mẫu tăng trên cả hai và mAP trung bình tăng so với W. Chỉ J đi tiếp theo tiêu chí này. Không dùng TU để chọn biến thể.

| Trên toàn bộ Sketchy, Ext-1 / Ext-2 | mAP | Mẫu trong top 10 toàn gallery | Thắng photo khác cùng lớp (%) | Trượt trong cửa sổ precision |
|---|---:|---:|---:|---:|
| W | 76,964 / 75,498 | 417 / 494 | 61,925 / 60,892 | 1.166 / 710 |
| I | 75,283 / 73,876 | 1.066 / 1.032 | 66,703 / 65,466 | 811 / 411 |
| J, sketch 0 và photo 8 | 76,957 / 75,522 | 604 / 646 | 63,493 / 62,364 | 1.159 / 704 |
| J, đảo 8 và 0 | 76,955 / 75,496 | 482 / 532 | 62,150 / 61,171 | 1.146 / 703 |
| J, cùng block 8 | 76,931 / 75,516 | 701 / 704 | 63,937 / 62,661 | 1.144 / 689 |
| W nhân exp(ρ−1) | 76,856 / 75,521 | 1.186 / 1.114 | 67,248 / 65,991 | 1.136 / 683 |

Thứ hạng hòa lấy trung bình. Chẩn đoán trúng ảnh mẫu đếm thứ hạng dưới 11. So với W, xác suất ảnh mẫu thắng photo khác cùng lớp tăng **1,568 [1,148, 2,022] / 1,471 [1,127, 1,826] điểm phần trăm**, dương ở 25/25 và 21/21 lớp. Riêng các sketch ngoài pilot, tỉ lệ trúng mẫu top 10 tăng 1,301 / 1,140 điểm phần trăm. So với Gaussian, J mất 4,105 / 3,687 điểm phần trăm trúng mẫu, còn lợi thế mAP chỉ +0,101 [0,066, 0,139] / +0,001 [−0,172, 0,179]. Độ sâu 8 và 8 cũng trúng mẫu nhiều hơn J ở 0 và 8. Chưa chứng minh tính cần thiết của cơ chế phức tạp này.

[Thử nghiệm Ext-1](results/post-full-sketchy_1.json) · [Ext-2](results/post-full-sketchy_2.json) · [Khóa trước TU](results/posterior-transfer-lock.json)

## Chạy lại từ pixel bằng API tách khỏi mã ablation

| Bộ dữ liệu | Truy vấn / photo | B1 mạnh | W | J | J trừ B1 về mAP | J trừ W về mAP |
|---|---:|---:|---:|---:|---:|---:|
| [Ext-1, all / 100](results/pixel-sketchy_1.json) | 14.179 / 17.100 | 68,460 / 73,863 | 76,964 / 80,512 | 76,957 / 80,531 | +8,497 [5,989, 11,154] | −0,007 [−0,021, 0,008] |
| [Ext-2, 200 / 200](results/pixel-sketchy_2.json) | 12.694 / 12.552 | 69,887 / 67,546 | 75,498 / 73,694 | 75,522 / 73,701 | +5,635 [2,174, 8,920] | +0,024 [−0,018, 0,070] |
| [TU, all / 100](results/pixel-tuberlin.json) | 2.130 / 27.262 | 69,852 / 75,107 | 75,216 / 78,892 | 75,227 / 79,009 | +5,375 [2,820, 8,313] | +0,011 [−0,028, 0,052] |

Hai số là mAP và precision, tính theo phần trăm. Trung bình đều các giao thức khác nhau là 69,400 / 75,893 / 75,902 cho B1 / W / J. Khoảng 95% tính từ 5.000 lần bootstrap ghép theo lớp với seed 42. Cả ba khoảng của J trừ W đều chứa 0. Mức tăng 6,502 điểm so với B1 thuộc về toàn phương pháp. Không thể gán mức này cho J. Khoảng tin cậy không điều chỉnh cho quá trình phát triển nhiều giả thuyết. Giữ nguyên mọi bản sao photo. Hai split Sketchy dùng để phát triển có giao nhau. TU đã được quan sát trong các đợt trước, chỉ đo chuyển giao lặp lại. Chưa có tập độc lập cuối cùng.

Mã SHA-256 của cấu hình trước TU là `7d7b520d69710280206c84027bf5a3740b6e2b7f41bbd8fe9e4547d2bae824d3`. Mã [chạy lại](../../../experiments/structure_conditioned_agreement/replay.py) dùng evaluator từng truy vấn trên Kaggle T4. Đầu ra W khớp từng phần tử với lần khóa trước. Chấm lại J từ ảnh cho sai khác AP trung bình tuyệt đối dưới 0,00022 điểm trên hai split so với lượt ablation. Mọi quyết định trúng mẫu top 10 và trượt cửa sổ precision đều khớp.

```python
from experiments.static_patch_read.replay import fixed_bank
from tf_sbir.structure_conditioned_retrieval import StructureConditionedRetrieval

model = StructureConditionedRetrieval(checkpoint, anchors, fixed_bank())
q = model.encode(sketch_batch, "sketch")
g = model.encode(photo_batch, "photo")
scores = model.scores(q, g)
```

Đầu vào giống [API gốc](../static-patch-read/README.md), mỗi ảnh chạy qua CLIP một lần. Lưu kết quả của từng photo độc lập. Tính H qua từng khối 768 photo để giới hạn bộ nhớ. Chi phí so khớp tăng do cần 601 phép min cho mỗi cặp bên cạnh tích vô hướng cấu trúc. Để kiểm tra bằng chứng đã lưu từ thư mục gốc repo, chạy lần lượt hai lệnh sau.

```sh
python -m experiments.structure_conditioned_agreement.verify
python -m experiments.structure_conditioned_agreement.verify_replay
```
