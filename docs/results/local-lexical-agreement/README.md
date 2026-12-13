# Từ nào giữ được bằng chứng khi người khác vẽ lại?

Một sketch có thể làm CLIP đổi từ đứng đầu khi thay thứ tự hai phép tính, gộp bằng chứng của 49 patch và đối chiếu với B1. Trên các sketch đổi từ, từ mới có lợi thế ngay cả khi dùng bản vẽ của lớp khác để kiểm tra. Sau khi so với đối chứng này, lợi thế trên bản vẽ khác cùng nguồn còn **8,83 / 7,08 điểm phần trăm**. Đối chiếu với photo cùng nguồn cho kết quả yếu hơn.

## Mốc so sánh và kết quả

B1 đã được đối chiếu ở k = 8 theo bản gốc và k = 601 theo cấu hình tốt nhất trong [năm cấu hình B1 chấm đủ hai split từ nghiên cứu trước](../baseline1-image-image-75/tuning.csv). Cả hai dùng β = 30, hàm truy vấn lịch sử và vòng lặp cosine từng sketch của KD-SBIR. Cấu hình k = 601 được dùng để tính mức tăng. Đối chứng W là tích vô hướng hai phân bố softmax từ CLS gốc trên 601 từ công khai. W nhân B1 dùng B1 k = 601. Cả hai đối chứng chỉ cần CLIP và từ điển cố định.

| Phương pháp | Ext-1 mAP@all / P@100 | Ext-2 mAP@200 / P@200 | TU mAP@all / P@100 | Trung bình đều mAP |
|---|---:|---:|---:|---:|
| B1 gốc k = 8 | 66,652 / 71,013 | 68,443 / 66,782 | 68,066 / 72,800 | 67,720 |
| B1 mạnh k = 601 | 68,460 / 73,863 | 69,887 / 67,546 | 69,852 / 75,107 | 69,400 |
| Chỉ W | 74,224 / 74,633 | 71,154 / 69,706 | 73,699 / 74,302 | 73,026 |
| W nhân B1 | 74,322 / 75,765 | 71,549 / 70,301 | 74,154 / 75,378 | 73,342 |
| Phản chiếu, gộp patch trước | 76,104 / 80,029 | 75,256 / 73,295 | 74,437 / 78,395 | 75,266 |
| Phản chiếu, đối chiếu B1 trước | **76,348 / 80,119** | **75,121 / 73,295** | **74,689 / 78,507** | **75,386** |

Trung bình đều là mô tả tổng hợp của ba giao thức có ngưỡng AP khác nhau. Chỉ tiêu đạt 75 trên từng bộ còn thiếu 0,311 điểm tại TU. Hai split Sketchy có lớp chung. Không coi ba cột là ba lần lặp độc lập. [Mã so sánh](../../../experiments/local_lexical_agreement/comparison.py) · [Cosine từng truy vấn](../../../experiments/local_lexical_agreement/strict_b1.py) · [Ext-1](results/strict-sketchy_1.json) · [Ext-2](results/strict-sketchy_2.json) · [TU](results/strict-tuberlin.json)

| Mức tăng mAP của hàng cuối và khoảng 95% ghép cặp theo lớp | Ext-1 | Ext-2 | TU |
|---|---:|---:|---:|
| So với B1 mạnh | +7,888 [5,594, 10,260] | +5,234 [1,658, 8,551] | +4,837 [2,472, 7,569] |
| So với W nhân B1 | +2,026 [−0,093, 4,494] | +3,572 [0,088, 7,469] | +0,535 [−1,547, 2,677] |
| Chỉ đổi thứ tự gộp | +0,244 [0,049, 0,439] | −0,136 [−0,447, 0,163] | +0,252 [−0,144, 0,660] |

Có 24/25, 18/21 và 22/30 lớp vượt B1 mạnh. Lấy mẫu lại 5.000 lần theo lớp với seed 42, giữ trọng số theo số truy vấn. Mức tăng trung bình 5,986 điểm so với B1 bao gồm cả những thành phần đã có từ trước. Đóng góp biên của việc đổi thứ tự gộp chỉ 0,120 điểm trung bình. Các khoảng chưa hiệu chỉnh cho lựa chọn phương pháp và nhiều phép so sánh. [Điểm và khoảng ghép cặp Ext-1](results/comparison-sketchy_1.json) · [Ext-2](results/comparison-sketchy_2.json) · [TU](results/comparison-tuberlin.json)

## Hai cách gộp khác nhau ở đâu?

Giữ [phép phản chiếu trong MLP cuối, cosine B1–photo, cosine patch và hiệp phương sai](../layernorm-fiber/README.md) cố định. Tại mỗi sketch, aᵢ là tỷ trọng độ lớn đóng góp của patch i vào thay đổi CLS cuối khi đưa thông điệp patch vào. Tổng aᵢ bằng 1. Chuẩn hóa từng vector value đã chiếu, trừ trung bình có trọng số a và nhân tổng độ lớn các đóng góp. Cộng kết quả vào embedding CLS gốc để đọc phân bố từ pᵢ(w) cho mỗi vị trí. Các vector cục bộ có trung bình đúng bằng embedding gốc. Gọi b(w) là phân bố B1 của sketch sau phản chiếu, Δ(w) là thay đổi logit CLIP do phản chiếu. Đặt m(w) = Σᵢ aᵢ pᵢ(w). Hai công thức trước khi chuẩn hóa qua w là

```text
Gộp patch trước        P₀(w) ∝ exp(Δ(w)/2) √b(w) √m(w)
Đối chiếu B1 trước    P₁(w) ∝ exp(Δ(w)/2) √b(w) Σᵢ aᵢ √pᵢ(w)
```

Chia hai biểu thức cho thấy P₁ tỷ lệ với P₀ nhân A(w), trong đó

```text
P(i | w) = aᵢ pᵢ(w) / m(w)
A(w)     = Σᵢ √(aᵢ P(i | w))
```

A là hệ số Bhattacharyya của hai phân bố vị trí. Nó bằng 1 khi điều kiện theo từ không đổi phân bố, và giảm khi bằng chứng cho từ dồn vào một số vị trí. Cách đọc này có thể giúp bỏ một liên tưởng chỉ xuất hiện ở một patch. Nó cũng có thể làm mất chi tiết nhỏ mang tính phân biệt. Ảnh không bị cắt, xoay hay lật. [Mã tính](../../../tf_sbir/local_lexical_agreement.py) · [API một ảnh](../../../tf_sbir/local_agreement_retrieval.py)

## Đối chứng về độ tin cậy

| Thay đổi phía sketch | Ext-1 | Ext-2 |
|---|---:|---:|
| P₀ | 76,104 | 75,256 |
| Giữ dãy xác suất đã sắp của P₀, lấy thứ tự từ của P₁ | 76,223 | 75,270 |
| Giữ thứ tự từ của P₀, lấy dãy xác suất đã sắp của P₁ | 76,203 | 75,108 |
| Tráo A giữa các từ | 76,010 | 75,167 |
| P₁ | 76,348 | 75,121 |

Ở Ext-2, thay dãy xác suất có thể giải thích phần lớn mức giảm. Hai phép thay thứ tự và dãy xác suất chỉ dùng để kiểm tra cơ chế. Ở Ext-1, P₁ hơn đối chứng tráo từ 0,338 [0,025, 0,668]. Ở Ext-2, chênh lệch là −0,047 [−0,553, 0,420]. [Phân tích Ext-1](results/spatial-test-sketchy_1.json) · [Ext-2](results/spatial-test-sketchy_2.json)

## Đối chứng khác lớp phát hiện thiên lệch có sẵn

Xét 1.042 / 1.038 truy vấn có từ đứng đầu thay đổi và có bản vẽ khác cùng ảnh nguồn. Hai từ cạnh tranh do P₀ và P₁ của từng sketch xác định. CLIP gốc xếp hai từ trên ảnh đích độc lập. Bảng ghi tỷ lệ từ mới thắng từ cũ, tính nửa điểm khi hòa, lấy trung bình bốn hoán vị. Mỗi đích có đối chứng cùng loại ảnh. Hình ảnh khác lớp vẫn có thể giống nhau. Kết quả chỉ đo sự nhất quán bên trong CLIP, không đánh đồng với tên đúng do con người xác nhận.

| Đích dùng để kiểm tra | Ext-1 | Ext-2 |
|---|---:|---:|
| Bản vẽ khác cùng nguồn | 68,45% | 65,39% |
| Bản vẽ của vật thể khác cùng lớp | 67,23% | 62,98% |
| Bản vẽ khác lớp | 59,62% | 58,31% |
| Đúng photo nguồn | 57,20% | 57,13% |
| Photo khác cùng lớp | 57,44% | 56,62% |
| Photo khác lớp | 52,74% | 51,25% |

Trừ đối chứng khác lớp, lợi thế trên bản vẽ cùng nguồn là 8,83 [3,83, 13,78] và 7,08 [3,27, 10,81] điểm phần trăm. Trên photo nguồn còn 4,46 [−1,04, 9,41] và 5,88 [0,76, 10,84]. Photo cùng lớp khác instance cho kết quả gần với đúng nguồn. Cần phân biệt ba khả năng gồm một số từ vốn dễ thắng, tín hiệu cùng lớp và tín hiệu chính vật thể đã vẽ. [Mã ghép cặp](../../../experiments/local_lexical_agreement/targets.py) · [Ext-1](results/targets-sketchy_1.json) · [Ext-2](results/targets-sketchy_2.json)

## Giới hạn của đóng góp

[TraceCLIP](https://arxiv.org/html/2607.26107v1) đã nghiên cứu đường truyền từ patch đến CLS. [Prediction-Level Hubness, mục 4 và 5.4](https://arxiv.org/html/2609.01103v1) chỉ ra thay đổi logit có thể ưu ái một số lớp và kiểm tra bằng can thiệp lên thiên lệch. [TG-CLIP, mục 3.4–3.5](https://arxiv.org/html/2612.08022v1) hiệu chỉnh token bằng tổ hợp vector text và dùng nhiều góc nhìn cho phân đoạn. Ở đây nghiên cứu một ảnh, với phép tách chính xác hệ số hỗ trợ theo từ, thí nghiệm thay thứ tự và đối chứng cùng miền trên các bản vẽ khác nhau của cùng vật thể. Hệ số Bhattacharyya và phép lấy trung bình hình học đã có tiền lệ. Bằng chứng hiện tại chưa cho thấy bản thân cơ chế mới đem lại mức tăng lớn và ổn định cần cho một đóng góp A*.

## Giao thức và tái lập

Hai Tesla T4 trên Kaggle, seed 42, OpenAI CLIP ViT-B/32 đóng băng, không gradient hay cập nhật trọng số. Một prompt theo miền cho 601 từ Open Images. Cùng 4.096 photo seen không nhãn làm mốc cố định cho phương pháp đầy đủ. Không tính thống kê từ gallery để điều chỉnh biểu diễn. Mọi dòng trong các gallery 17.100 / 12.552 / 27.262 được giữ nguyên, gồm 12 / 47 / 400 dòng trùng byte. Một ảnh mốc trùng byte với ảnh đánh giá và được giữ theo giao thức. Nhãn và ID nguồn dùng để chấm, chọn pilot và phân tích sau xếp hạng.

Chọn bằng trung bình hai pilot, sau đó chấm cả 14.179 / 12.694 sketch trên hai split Sketchy. Khóa tại `5154ce0` trước khi chuyển sang 2.130 sketch TU. TU đã được quan sát trong nghiên cứu trước. Đây là đánh giá chuyển bộ lặp lại, chưa có tập độc lập cuối cùng. [Quyết định](results/local-lock.json) · [Điểm TU](results/local-full-tuberlin.json)

Sau khi khóa, kiểm tra riêng 25 cấu hình B1 trên Sketchy. Pilot đề xuất k = 601, β = 5 cho phân bố và k = 32, β = 10 cho vector text. Điểm đầy đủ 76,207 / 75,203, trung bình giảm 0,029 so với k = 601 ở cả hai bước và β lần lượt 10 / 30. Giữ cấu hình gốc. [Pilot](results/calibration-plan.json) · [Ext-1](results/calibration-full-sketchy_1.json) · [Ext-2](results/calibration-full-sketchy_2.json)

Lần chạy từ ảnh gốc qua API cho 76,348219 / 75,120452 / 74,688293. Mã hóa lại toàn bộ sketch, dùng lại các đặc trưng photo đã chạy độc lập bằng cùng API phía photo. Sai khác mAP lớn nhất 0,000453 điểm, AP từng truy vấn lệch tối đa 0,4133 điểm. Hai phép tính cosine theo từng truy vấn và nhân ma trận cũng lệch nhẹ ở một số vị trí gần bằng điểm. So với tổng hợp B1 k = 8 lịch sử, lần chạy cosine từng truy vấn lệch tối đa 0,000008 điểm mAP và 0,000936 điểm precision. [Mã chạy lại](../../../experiments/local_lexical_agreement/pixel.py) · [Ext-1](results/pixel-sketchy_1.json) · [Ext-2](results/pixel-sketchy_2.json) · [TU](results/pixel-tuberlin.json)

Ví dụ với CUDA, checkpoint và ngân hàng mốc có mã băm trong [hướng dẫn tài nguyên](../layernorm-fiber/README.md). Chạy tại thư mục gốc của kho.

```python
from PIL import Image
from tf_sbir.local_agreement_retrieval import LocalAgreementRetrieval

model = LocalAgreementRetrieval("ViT-B-32.pt", "anchors.pt")
with Image.open("sketch.png") as sketch:
    q = model.encode([sketch], "sketch")
with Image.open("photo1.jpg") as first, Image.open("photo2.jpg") as second:
    g = model.encode([first, second], "photo")
scores = model.scores(q, g)
```

Kiểm tra tệp, mã nguồn, thứ tự và điểm từng truy vấn không cần GPU.

```powershell
python -m experiments.local_lexical_agreement.verify
python -m experiments.local_lexical_agreement.fair
python -m pytest tests/test_local_lexical_agreement.py tests/test_layernorm_fiber.py tests/test_visual_patch_nullspace.py -q
```
