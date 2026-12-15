# Bao nhiêu chênh lệch giữa sketch và photo do cách đọc CLIP?

**Đính chính về prompt.** [Mã hóa lại đủ 601 tên](../fixed-prefix-routing/README.md) xác nhận bảng đã lưu dùng `a sketch of a {t}.` và `a photo of a {t}.` Các số liệu dưới đây dùng chính bảng đó. Ký hiệu D hoặc draw trong mã cũ chỉ phía sketch.

**Kết quả chính.** Với cùng bằng chứng vị trí, hai đầu đọc khác nhau giải thích 89,5% / 81,0% chênh lệch trung bình về khối lượng xác suất bị di chuyển trên hai split Sketchy. Mức còn lại phụ thuộc ảnh. Ngay cả khi dùng CLIP gốc với cùng prompt cho hai miền, phân bố từ của sketch vẫn phân tán hơn. Đổi prompt khi giữ các bước khác cố định có ảnh hưởng nhỏ hơn phép kết hợp với prior B1.

## Động cơ

Ở [pilot đổi phía](../word-spatial-agreement/side.md), cùng một dấu không gian có ảnh hưởng lớn hơn nhiều nếu dùng nó để cập nhật sketch. Nhưng trong hệ thống này, sketch và photo khác nhau cả về ảnh lẫn quy tắc tính xác suất từ. Chênh lệch của hai đường suy luận không thể tự nó chứng minh thuộc tính của hai miền ảnh.

[Levine và cộng sự](https://arxiv.org/pdf/2303.12748) khảo sát hiệu chuẩn phân loại CLIP qua nhiều prompt và bộ dữ liệu, với một nhiệt độ học được. [Sain và cộng sự, CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/papers/Sain_CLIP_for_All_Things_Zero-Shot_Sketch-Based_Image_Retrieval_Fine-Grained_or_CVPR_2023_paper.pdf) học prompt thị giác riêng cho hai miền và cập nhật tham số LayerNorm trong SBIR. Nghiên cứu này giữ toàn bộ tham số, không học nhiệt độ, không dùng nhãn đúng của một từ. Câu hỏi là khi đổi đầu đọc trên **cùng ảnh**, phần chênh lệch nào biến mất và phần nào còn dự đoán được hạng của nguồn?

## Kiểm tra trên từng cặp gốc

14.179 / 12.694 sketch, 2.500 / 2.100 nguồn, 25 / 21 lớp. Mỗi split giữ đủ 17.100 / 12.552 photo. Một vector đầu ra và một tập 49 đóng góp patch trong một lượt CLIP cho mỗi dòng. Đổi quy tắc đọc trên cùng các tensor, không đổi pixel. Tất cả can thiệp lên từ dùng đủ 601 danh từ. Các phân bố mang cùng prior được tính từ chính ảnh đang xét.

- **D và P gốc** dùng softmax của 100 lần cosine CLS với cùng prompt sketch hoặc photo cho cả hai miền.
- **D và P sau phản chiếu** dùng đúng dịch chuyển logit của [đầu đọc đã khóa](../layernorm-fiber/README.md). Phía photo của phương pháp dùng P sau phản chiếu, gọi là Y.
- **Prior** là phân bố B1 với β = 10 sau phản chiếu. **Kết hợp** là trung bình nhân đã chuẩn hóa của prior và D sau phản chiếu.
- **Cục bộ**, gọi là L, đưa trung bình nhân vào trong phép gộp 49 bản đồ từ theo đúng [nhánh sketch](../local-lexical-agreement/README.md). So sánh kết hợp với cục bộ thay đồng thời cách đọc patch và cách gộp.

Với s là bản đồ tương phản sketch và mᵢ là bản đồ photo cho từ i, đặt Cᵢ = 1/2 + arcsin(sᵀmᵢ)/π theo [phép thử vị trí](../word-spatial-agreement/README.md). Trong phép đo thứ nhất, giữ C cố định khi thay ảnh hoặc đầu đọc của phân bố a. Gọi Zₐ = Σᵢ aᵢ Cᵢ, a⁺ᵢ = aᵢ Cᵢ / Zₐ. Đo độ phân tán Gini bằng 1 − Σᵢ aᵢ² và khối lượng di chuyển TV bằng ½Σᵢ |a⁺ᵢ − aᵢ|.

Với F là một trong hai phép đo, S và P lần lượt là ảnh sketch và photo của cùng nguồn. Lấy trung bình hai thứ tự đổi ảnh và đầu đọc.

```text
Tổng       = F(S,L) − F(P,Y)
Đầu đọc    = [F(S,L) − F(S,Y) + F(P,L) − F(P,Y)] / 2
Ảnh        = [F(S,L) − F(P,L) + F(S,Y) − F(P,Y)] / 2
```

Phần tương tác được chia đều. Tỷ lệ dưới đây là tỷ số hai trung bình có dấu, phụ thuộc hai đầu đọc đang so sánh. Ảnh là phần còn lại trong phép đổi chéo trên các cặp đã quan sát. Không thể quy riêng cho texture, tư thế, chủ thể hoặc người vẽ.

| Đại lượng nhân 100 | Chênh lệch | Phần đầu đọc | Phần ảnh | Tỷ lệ đầu đọc |
|---|---:|---:|---:|---:|
| Gini, Ext-1 | 48,633 | 32,636 | 15,997 | 67,11% |
| Gini, Ext-2 | 52,587 | 32,988 | 19,598 | 62,73% |
| TV, Ext-1 | 5,013 | 4,485 | 0,528 | 89,48% |
| TV, Ext-2 | 5,455 | 4,419 | 1,037 | 81,00% |

**Dự đoán 1 đạt.** Khoảng 95% cho phần ảnh của TV là [0,053, 1,018] / [0,377, 1,764]. Đầu đọc đóng góp dương về Gini và TV trên 25/25 và 21/21 lớp. Đổi Y sang D sau phản chiếu, thêm prior rồi thay bằng đầu đọc cục bộ đóng góp lần lượt +0,115 / +0,058, +3,244 / +3,208 và +1,126 / +1,153 vào TV nhân 100. Đây là phân rã theo thứ tự này. Khoảng của bước đổi prompt chứa 0. Khi áp cùng D gốc cho hai miền, Gini của sketch vẫn cao hơn 23,610 / 31,142 điểm. Với cùng P gốc, chênh lệch là 22,974 / 28,552 điểm.

Đặt W = Σᵢ pᵢ yᵢ, p và y là xác suất từ của sketch và photo. Khi cập nhật một phía, trung bình |W⁺ − W| trên nguồn thật là 0,01557 / 0,01349 nếu cập nhật p và 0,00174 / 0,00139 nếu cập nhật y. Tỷ số 8,95 / 9,73 lần. Giá trị này không phải tỷ số của TV.

## Nếu đổi bên tạo bản đồ thì dấu có đảo?

Gọi Wₚ⁺, Wᵧ⁺ là xác suất trùng từ sau cập nhật một phía. Hai đại lượng dùng chung tử số Σᵢ pᵢ yᵢ Cᵢ. Vì vậy log(Wₚ⁺ / Wᵧ⁺) = log Zᵧ − log Zₚ, ký hiệu R. Dấu dương nghĩa là cập nhật sketch cho xác suất trùng tên lớn hơn cập nhật photo. Mọi R được tính theo log tự nhiên. Khi đổi bên tạo bản đồ vẫn giữ thứ tự p và y. Photo tạo bản đồ thì dùng tương phản sketch. Sketch tạo bản đồ thì dùng tương phản photo.

| R trung bình nhân 100, dùng prompt photo để tạo bản đồ | D gốc hai bên | P gốc hai bên | L trên sketch và Y trên photo |
|---|---:|---:|---:|
| Bản đồ photo | 6,476 / 8,508 | 6,319 / 8,790 | 14,141 / 15,516 |
| Bản đồ sketch | −0,454 / −0,399 | −0,014 / +0,077 | 4,995 / 5,571 |

**Dự đoán 2 không lặp lại trên hai split.** Dùng bản đồ photo cho R dương với cả D và P. Khi đổi sang bản đồ sketch, bốn khoảng 95% của hai cột đầu đều chứa 0. Trên Ext-2, P gốc có dấu dương rất nhỏ. Với đầu đọc bất đối xứng, cả hai cách tạo bản đồ đều cho R dương. Đổi hai đầu đọc cho nhau cho R âm ngay cả khi giữ bản đồ photo, −5,864 / −3,599. Thử lại với prompt sketch cho bản đồ và hai đầu đọc gốc vẫn cho biên nhỏ khi sketch tạo bản đồ. Dấu của R phụ thuộc mạnh vào đầu đọc.

## Tách lợi thế khớp nguồn ra khỏi chênh lệch trung bình

Trong mỗi lớp, mỗi sketch được so với tất cả photo khác. Ngoài ra, so riêng với 99 nguồn khác của lớp để tránh lẫn với các photo mở rộng không có bản vẽ. Chỉ dùng nhãn và quan hệ nguồn khi đo sau tính điểm. Mỗi cặp hòa chia đôi, không bỏ ảnh trùng byte.

| Chỉ số dùng để xếp cao hơn, đầu đọc L và Y | Thắng mọi đối thủ cùng lớp (%) | Thắng nguồn khác cùng lớp (%) |
|---|---:|---:|
| Zᵧ | 65,428 / 65,537 | **62,918 / 63,571** |
| Zₚ | 53,884 / 52,853 | 51,642 / 51,242 |
| R | 61,052 / 61,873 | 60,219 / 60,780 |
| R với hoán vị từ seed 42 | 47,906 / 49,812 | 49,264 / 49,507 |
| R khi sketch tạo bản đồ | 56,715 / 57,178 | 54,543 / 55,631 |
| Hiệu R của hai cách tạo bản đồ | 55,215 / 55,208 | 55,947 / 55,547 |

**Dự đoán 3 đạt nhưng có đối chứng tốt hơn.** R cao hơn 50% trên nhóm nguồn khác 10,219 [7,670, 12,703] / 10,780 [7,993, 13,427] điểm phần trăm. Trên những nguồn không thuộc pilot, mức tăng là 10,125 / 10,959. Đặt trọng số đều theo nguồn, mức tăng là 10,022 / 10,587. Tuy nhiên R kém Zᵧ 2,699 [1,850, 3,620] / 2,791 [2,076, 3,591] điểm phần trăm. Zᵧ vẫn cần bản đồ tương phản của từng sketch. Nó không dùng từ do sketch chọn. [Thử đổi xác suất theo thứ tự từ](rank.md) kiểm tra liệu Zᵧ mạnh hơn Zₚ vì thứ tự khác hay vì photo có xác suất tập trung hơn.

## Tái lập và giới hạn

[Encoder và giả thuyết](../../../experiments/spatial_evidence_crossover/encode.py) ở `621273d1`, [phép đo](../../../experiments/spatial_evidence_crossover/study.py) ở `077dd73c`. [Ext-1](results/probe-sketchy_1.json) · [Ext-2](results/probe-sketchy_2.json). Dùng Kaggle hai T4, seed 42, không gradient, cùng CLIP ViT-B/32 và cùng tài nguyên với WG. Các tensor riêng từng ảnh lưu tạm trên Kaggle, các thống kê dùng để kiểm tra lưu theo truy vấn. Lặp lại trên cùng gallery, lấy mẫu lại 5.000 lần theo lớp, chưa hiệu chỉnh nhiều phép thử. Không chọn tham số, không chấm TU. Các tỷ lệ thắng là chỉ số chẩn đoán trong lớp, không phải mAP hay độ chính xác phân loại.

```text
python -m pytest tests/test_spatial_evidence_crossover.py -q
python -m experiments.spatial_evidence_crossover.verify
```
