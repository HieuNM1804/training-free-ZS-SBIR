# Một hình vẽ ở đầu vào khớp với photo ở đâu trong CLIP?

Ở phép đo tìm đúng photo mẫu, hai phía có vai trò khác nhau. Đọc 49 patch của sketch **trước block 1** và photo **sau block 8** tìm đúng mẫu trong top 10 cho **676 / 14.179** và **769 / 12.694** truy vấn. Đảo hai phía chỉ còn 99 và 126. Đọc cả hai sau block 8 cho 470 và 528. Cả ba phép thử dùng cùng cosine giữa các quan hệ nội ảnh, giữ nguyên 17.100 / 12.552 ứng viên. Đây là phép đo bổ sung về đúng vật thể. mAP của benchmark coi mọi photo cùng lớp là đúng.

![Tỷ lệ trúng top 10 của ba cách đọc khi thay đổi độ sâu](depth.png)

## Sự bất đối xứng xuất hiện từ đâu?

[Chẩn đoán đầu vào](../patch-input-domain/README.md) tách phần hằng theo không gian của mỗi bộ lọc conv1. Tại vị trí i, gọi cᵢ là đáp ứng của phần này, yᵢ là đầu ra đầy đủ cộng vị trí, cả hai đã trừ trung bình theo chiều đặc trưng. Tỷ phần chiếu hᵢ = cᵢᵀyᵢ / ‖yᵢ‖² thay đổi mạnh giữa vùng phẳng và vùng có chi tiết. Đây là **một số trên mỗi patch**, có dấu. Block 0 dùng cả vector 768 chiều qua ln_pre, trước transformer.

Với mỗi ảnh, tính bình phương khoảng cách giữa mọi cặp patch. Loại thành phần cộng theo từng vị trí và phần lặp theo độ dời trên lưới theo [phép chiếu đã cố định](../patch-relation-geometry/README.md), sau đó chuẩn hóa L2 trên 1.176 cạnh. Gọi R là phép đọc này. Khi dùng h, khoảng cách là (hᵢ − hⱼ)². Vì hai bình phương ở đầu mút bị loại, R(h) chỉ cần tích −2hᵢhⱼ. Với đầu ra vector, dùng tích vô hướng sau khi trừ trung bình theo chiều đặc trưng. Tất cả toán tử dùng ảnh hiện tại và lưới 7 × 7. Các lớp được khảo sát riêng rẽ. Không gộp điểm qua các lớp.

Gọi z là vector quan hệ block 8, u = R(h), a = (zᵀu)u, b = z − a. Mỗi ảnh có u riêng. Cosine giữa z của sketch và photo gồm bốn tích vô hướng. Với từng sketch, lấy điểm mẫu trừ trung bình điểm **tất cả các photo khác cùng lớp** rồi lấy trung bình theo truy vấn. Các cột dưới chia từng số hạng cho trung bình của tổng. Tổng có thể khác 100% do làm tròn.

| Phần của chênh lệch điểm | Ext-1 | Ext-2 |
|---|---:|---:|
| a sketch × a photo | 13,27% | 15,64% |
| a sketch × b photo | **55,40%** | **53,94%** |
| b sketch × a photo | −1,22% | 0,45% |
| b sketch × b photo | 32,56% | 29,97% |
| Tổng trước khi chia | 0,11238 | 0,10973 |

Số hạng thứ hai lớn hơn số hạng thứ ba ở **25/25 và 21/21 lớp**. Chênh lệch tuyệt đối là 0,06364 [0,05506, 0,07210] và 0,05870 [0,04892, 0,06796]. Thay u bằng quan hệ block 0 vẫn có 54,20% / 52,63% ở chiều thuận và −3,05% / −0,19% ở chiều ngược. Phép tách mô tả chênh lệch điểm trung bình. Tỷ lệ này không phải tỷ lệ lỗi hay tỷ lệ nguyên nhân. Phần b trực giao với u trong từng ảnh. Nó vẫn có thể chứa các hàm phi tuyến của bố cục đầu vào.

[Mã đo](../../../experiments/relation_origin/study.py) · [Ext-1](results/origins-sketchy_1.json) · [Ext-2](results/origins-sketchy_2.json)

## Kiểm tra bằng thay đổi riêng một phía

Giữ một phía tại h, thay đổi độ sâu phía kia từ 0 đến 12. Khi photo đi từ 0 đến 8, số truy vấn trúng top 10 tăng từ 190 lên 649 và từ 250 lên 727. Khi giữ photo tại h và đưa sketch qua cùng các block, số lượt trúng đi từ 273 xuống 121 và từ 363 xuống 185. Cả hai split đổi chiều giữa block 2 và 3 nếu xét số lượt trúng của hai đường trên hình. Block 8 đã được chọn từ [nghiên cứu trước](../patch-relation-geometry/README.md). Riêng h của sketch trên Ext-1, block 7 có 660 lượt, nhiều hơn block 8.

| Biểu diễn sketch × photo | Số trúng top 10 toàn gallery Ext-1 / Ext-2 | Xác suất mẫu thắng một photo khác cùng lớp Ext-1 / Ext-2 |
|---|---:|---:|
| Block 0 × 0 | 222 / 282 | 57,79% / 59,38% |
| Block 8 × 8 | 470 / 528 | 71,71% / 70,53% |
| Block 12 × 12 | 179 / 254 | 64,78% / 63,97% |
| h × block 8 | 649 / 727 | 74,58% / 73,58% |
| Block 8 × h | 121 / 185 | 53,62% / 53,81% |
| Block 0 × 8 | **676 / 769** | **74,61% / 73,83%** |
| Block 8 × 0 | 99 / 126 | 48,26% / 50,83% |
| Năng lượng đầu vào × block 8 | 607 / 670 | 74,12% / 73,47% |
| Thành phần chính thứ nhất ở block 8 × block 8 | 426 / 497 | 73,23% / 71,81% |
| Các thành phần còn lại ở block 8 × block 8 | 19 / 16 | 39,56% / 40,05% |

So với 8 × 8, chênh lệch tỷ lệ trúng top 10 của 0 × 8 là +1,45 [0,63, 2,35] và +1,90 [0,97, 2,84] điểm phần trăm. So với 8 × 0 là +4,07 [2,81, 5,37] và +5,07 [3,62, 6,55]. Có 442 / 453 photo mẫu có ít nhất một bản vẽ trúng, trong đó 166 / 182 có từ hai bản vẽ trúng trở lên. Bản đồ một số h thu được phần lớn lợi ích, song kém 0 × 8 khoảng 0,19 / 0,33 điểm phần trăm.

Thành phần chính thứ nhất (PC1) được tính riêng từ Gram của 49 token đã trừ trung bình theo vị trí, dùng tích ngoài nên không cần chọn dấu. Hướng PC1 chỉ chiếm trung bình 34,24% / 34,65% phương sai patch sketch và 22,37% / 23,42% trên photo. Khi dùng R(PC1) thay u trong phép tách, riêng tích a × a đã chiếm 87,61% / 87,12% chênh lệch trung bình. Tuy nhiên, nếu chỉ dùng PC1 của hai phía, số lượt trúng giảm xuống 300 / 363. Dùng phần còn lại ở cả hai phía cho 347 / 411. Thay riêng sketch bằng phần còn lại trong khi giữ nguyên photo còn cho kết quả dưới 50% ở phép so nội lớp. Phép bỏ PC1 trong không gian token khác với trừ hình chiếu trong không gian quan hệ vì còn có bước bỏ ảnh hưởng lưới và chuẩn hóa.

[Truy vết](../../../tf_sbir/relation_origin.py) · [So hai chiều](../../../experiments/relation_origin/profile.py) · [Ext-1](results/profile-sketchy_1.json) · [Ext-2](results/profile-sketchy_2.json)

## Đưa vào truy hồi theo lớp

Giữ nguyên [phương pháp chính](../local-lexical-agreement/README.md) và phép nhân exp(cosine − 1) trong [nghiên cứu quan hệ](../patch-relation-geometry/README.md). Ký hiệu b̂ là b chuẩn hóa về đơn vị. Giả thuyết chính trước lượt này là bỏ phần photo đã giải thích được bằng h của chính nó. Nếu nhánh này đúng, nó phải hơn cả chiều ngược và mốc chưa thêm cấu trúc về trung bình đều mAP hai split. Điều kiện kiểm tra TU còn yêu cầu cả hai mAP đạt 75 và tăng tỷ lệ tìm mẫu trên cả hai split.

| Quan hệ thêm vào | Ext-1 mAP@all / P@100 | Số trúng top 10 | Ext-2 mAP@200 / P@200 | Số trúng top 10 |
|---|---:|---:|---:|---:|
| Giữ nguyên | **76,348 / 80,119** | 389 | 75,121 / 73,295 | 437 |
| z × z | 76,140 / 80,108 | 1.066 | 75,090 / 73,242 | 991 |
| h × h | 76,267 / 80,081 | 729 | 74,966 / 73,198 | 749 |
| h × z | 76,226 / 80,159 | **1.124** | **75,126 / 73,273** | **994** |
| z × h | 76,233 / 80,058 | 601 | 74,933 / 73,172 | 667 |
| z × b̂ | 76,148 / 80,122 | 1.014 | 75,102 / 73,258 | 885 |
| b̂ × z | 76,190 / 80,087 | 709 | 75,092 / 73,265 | 701 |
| b̂ × b̂ | 76,191 / 80,092 | 742 | 75,088 / 73,277 | 744 |

Giả thuyết chính bị bác bỏ theo điều kiện trên. Hướng h × z tăng trúng top 10 so với mốc chưa thêm cấu trúc ở **mọi lớp** trên cả hai split. Mức tăng chung là +5,18 [3,74, 6,73] và +4,39 [3,15, 5,76] điểm phần trăm. mAP thay đổi −0,122 [−0,168, −0,076] và +0,005 [−0,179, 0,192] điểm. Hướng này chỉ có lợi rõ trên Ext-1 khi so với z × z, cả về trúng top 10 (+0,409 điểm phần trăm) và mAP (+0,086 điểm). Việc gắn bố cục chính xác với việc nhận ra lớp vẫn có thể làm thiệt những ứng viên khác tư thế.

[Điều kiện và phép thử](../../../experiments/relation_origin/direction.py) · [Ext-1](results/direction-sketchy_1.json) · [Ext-2](results/direction-sketchy_2.json)

## Kiểm tra riêng block 0 × 8 từ pixel

Sau khi quan sát hai chiều, chạy lại 0 × 8 trên tất cả ảnh gốc bằng [API một lượt](../../../tf_sbir/asymmetric_relation_retrieval.py) và chấm từng truy vấn bằng KD-SBIR. Mã hóa riêng một ảnh và lặp lại trong lô cho sai số lớn nhất 0,000031 ở bốn phép thử. Tái lập đủ mọi trạng thái top 10 của nhánh chỉ dùng cấu trúc, hạng trung bình lệch nhiều nhất 2 bậc.

| Phương pháp | Ext-1 mAP / P | Trúng mẫu top 10 | Ext-2 mAP / P | Trúng mẫu top 10 |
|---|---:|---:|---:|---:|
| Chỉ cosine giữa hai vector quan hệ | 4,959 / 7,745 | 676 | 13,003 / 8,122 | 769 |
| Kết hợp với phương pháp chính | 76,236 / 80,160 | 1.116 | 75,138 / 73,291 | 981 |

So với phương pháp chính, kết hợp này tăng trúng mẫu 5,13 [3,63, 6,77] và 4,29 [3,07, 5,64] điểm phần trăm. mAP thay đổi −0,112 [−0,156, −0,068] và +0,017 [−0,169, 0,206]. Chưa đạt điều kiện chuyển sang TU. Phần lớn điểm phân biệt lớp đến từ phương pháp chính. [Mã chạy](../../../experiments/relation_origin/replay.py) · [Ext-1](results/replay-sketchy_1.json) · [Ext-2](results/replay-sketchy_2.json)

Ví dụ với CUDA, dùng các tệp của [phương pháp chính](../local-lexical-agreement/README.md). Kết quả chỉ cấu trúc có thể đọc từ cùng một lần suy luận. Các mốc và từ điển dùng để tính điểm kết hợp.

```python
from PIL import Image
from tf_sbir.asymmetric_relation_retrieval import AsymmetricRelationRetrieval

model = AsymmetricRelationRetrieval("ViT-B-32.pt", "anchors.pt")
with Image.open("drawing.png") as sketch, Image.open("candidate.jpg") as photo:
    q = model.encode([sketch], "sketch")
    g = model.encode([photo], "photo")
structure = model.structure_scores(q, g)
combined = model.scores(q, g)
```

## Phạm vi đóng góp

[Splice](https://arxiv.org/pdf/2311.12193) đã dùng tương đồng nội ảnh để giữ cấu trúc. [Partial distance correlation](https://arxiv.org/pdf/1310.2926) đã mô tả U-centering và chiếu lên phần bù trực giao. Phép đo ở đây dùng hai hướng tham chiếu riêng theo ảnh và thêm thành phần độ dời. [DINOv2, mục PCA của patch](https://arxiv.org/pdf/2304.07193) dùng thành phần chính để quan sát tiền cảnh. Ở đây chỉ dùng CLIP ViT-B/32 và không cắt vùng theo PCA. [Finding Distributed Object-Centric Properties](https://arxiv.org/html/2603.26127v1) cũng chỉ ra các bản đồ riêng lẻ có thể lẫn tiền cảnh và nền. Không có nhãn mặt nạ để xác định PC1 trong thí nghiệm này là vật thể.

Điểm đáng kiểm tra tiếp là chiều biến đổi bất đối xứng. CLIP tạo ra biểu diễn photo khớp dần với cấu trúc sketch có sẵn từ đầu. Dùng cùng độ sâu cho hai phía làm mất một phần khả năng phân biệt. Có thể người vẽ giữ bố cục của ảnh mẫu, khiến hiệu ứng mạnh hơn tình huống vẽ từ trí nhớ. Các phép thử chưa loại trừ ảnh hưởng của nền và bố cục. Chưa có dữ liệu độc lập để kết luận tổng quát.

## Tái lập

Hai T4 Kaggle, seed 42, một lượt CLIP đóng băng mỗi ảnh mỗi nhánh. Mọi dòng trùng đều giữ nguyên. ID nguồn, lớp và thông tin bản vẽ lặp chỉ dùng đo sau khi tính điểm. Điểm ảnh–ảnh theo cấu trúc chỉ dùng đặc trưng thị giác. Cấu hình kết hợp kế thừa 601 từ Open Images, hai prompt theo miền và 4.096 photo seen cố định của phương pháp chính. Không chỉnh k hay β. Hai split Sketchy đã dùng thăm dò và chung bốn lớp. Khoảng 95% lấy mẫu lại 5.000 lần theo lớp, giữ trọng số theo số truy vấn, chưa hiệu chỉnh cho chọn phương pháp và nhiều so sánh.

Số trúng khi hạng trung bình có hòa điểm nhỏ hơn 11, tính trước phép đổi thang của evaluator. So hai cỡ lô 64 và 256 trên h × z và z × h, hạng toàn gallery lệch ở 30 / 23 lượt trên Ext-1 và 24 / 18 lượt trên Ext-2, tối đa 1,5 bậc. Không lượt nào đổi trạng thái top 10. mAP và P dùng evaluator gốc trên lô kiểm tra mỗi 4.096 truy vấn và cách tính tương đương theo lô cho các hàng khác.

```powershell
python -m experiments.relation_origin.verify
python -m experiments.relation_origin.figure
python -m pytest -q tests/test_relation_origin.py
```
