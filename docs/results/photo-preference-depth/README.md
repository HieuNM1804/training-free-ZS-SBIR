# Hai sketch khác nguồn bắt đầu cùng chọn một photo ở đâu?

**Kết quả trên hai split Sketchy.** Cosine CLS và tích trùng từ đều hay đưa cùng một nhóm nhỏ ảnh lên đầu danh sách. Nhưng mức trùng giữa hai nhóm photo này chỉ cao hơn ngẫu nhiên một chút. Những photo mà hệ thống kết hợp ưu tiên đã bắt đầu nổi lên từ giữa mạng. Chênh lệch độ tập trung từ của nhóm này xuất hiện rõ muộn hơn, ngay tại attention cuối. Kết quả này giúp loại bỏ cách giải thích đơn giản rằng phân bố từ trở nên nhọn đã tạo ra toàn bộ sự ưu tiên chung giữa các sketch.

## Tách ba câu hỏi

[So sánh hai cặp sketch và photo](../paired-domain-geometry/README.md) đã chỉ ra rằng CLIP gốc thường ưu tiên cùng một photo. Phép thử cũ chỉ có hai ứng viên. Một photo có thể thắng nhiều lần trong các cặp ngẫu nhiên nhưng vẫn không vào đầu danh sách. [Đổi vai đối thủ](../conditional-name-residual/direction.md) cũng cho thấy nếu chỉ đánh giá trên những ảnh có điểm cao, hiệu quả quan sát được của một thành phần có thể phụ thuộc vào cách chọn nhóm.

Ở đây giữ nguyên bốn điểm. N là cosine của CLS gốc. W là tích vô hướng hai phân bố trên 601 từ. G chứa đường text, cosine patch và hệ số hiệp phương sai. WG là [tích đã khóa](../static-patch-read/README.md), chưa thêm phần kiểm chứng từng từ. Ba [dự đoán trước khi chạy](../../../experiments/photo_preference_depth/study.py) đặt cùng tiêu chuẩn ở cả hai split Sketchy.

1. Những photo mà WG thường chọn giống với những photo W thường chọn hơn so với G hoặc N.
2. WG ưu tiên photo có phân bố từ tập trung ở đầu ra CLIP gốc. Hơn nửa chênh lệch này xuất hiện sau MLP 10.
3. N và WG ưu tiên một số photo giống nhau. Hơn nửa mức trùng vượt ngẫu nhiên ở đầu ra xuất hiện sau MLP 10.

### Đếm đúng hàng photo

Tính cả bốn bảng điểm trên mọi dòng trước khi xét lớp và nguồn. Sau đó, trong mỗi lớp có n photo, gọi pᵢ(x) là mức tham gia của dòng x vào 10 vị trí đầu của sketch i. Dòng có điểm cao hơn ngưỡng nhận 1. Chia đều số chỗ còn lại cho mọi dòng hòa ở ngưỡng. Giữ thứ tự và số lượng ảnh gốc. Với hai đầu đọc P, Q, lấy kỳ vọng trên mọi cặp có thứ tự của **hai bản vẽ cùng lớp nhưng khác photo nguồn**.

```text
R(P,Q) = [Eᵢⱼ Σₓ pᵢ(x) qⱼ(x) / 10 − 10/n] / (1 − 10/n)
```

Đây là [chỉ số Kuncheva, công thức 3](https://lucykuncheva.co.uk/papers/lkAIA07.pdf) với phần giao kỳ vọng khi phá hòa độc lập. Hai danh sách ngẫu nhiên độc lập có kỳ vọng 0. Hai danh sách trùng tuyệt đối và không hòa có R = 1. Khi P = Q, R đo mức lặp giữa các bản vẽ. R lớn còn có thể do ảnh đại diện tốt cho lớp hoặc lớp chứa nhiều vật thể rất giống nhau. Vì vậy đo thêm xác suất chọn đúng ảnh nguồn và xác suất một bản vẽ khác nguồn chọn chính ảnh đó. Mọi so sánh dùng ID dòng, không gộp ảnh trùng. Chỉ loại cặp bản vẽ cùng nguồn khỏi phép tính R.

Mỗi lớp có một R. Trọng số gộp là số cặp hợp lệ trong lớp, tổng cộng 8.029.420 / 7.693.378. Những chỉ số trên từng sketch, gồm cả hiệu giữa xác suất lấy đúng nguồn và xác suất bản vẽ khác lấy nguồn đó, dùng trọng số số sketch. Khoảng 95% lấy mẫu lại 5.000 lần theo lớp, seed 42. Chúng mô tả độ nhạy với tập lớp, chưa hiệu chỉnh cho việc thăm dò nhiều giả thuyết. Hai split có bốn lớp chung.

### Đọc qua độ sâu

Tại đầu vào và ngay sau từng attention hoặc MLP, áp dụng cùng LayerNorm cuối, phép chiếu 768 → 512 và chuẩn hóa L2 của mô hình gốc. Cách này dùng cùng hệ tọa độ tại 25 trạng thái. Nó khác với việc [phân bổ từng cập nhật vào đầu ra cuối](https://arxiv.org/pdf/2310.05916) vì tính lại hệ số chuẩn hóa ở mỗi trạng thái. Các lớp sớm chưa được huấn luyện để đi thẳng vào đầu đọc cuối. Mức tăng ở một bước mô tả cách thông tin biểu hiện qua đầu đọc này và chưa cho biết điều gì xảy ra nếu bỏ bước đó.

Đo cosine khi cả hai miền ở cùng độ sâu, khi giữ sketch cuối và chỉ thay photo, khi giữ photo cuối và chỉ thay sketch. Xét thêm A = Σ√pᵢ / √601 với p là softmax của 100 lần cosine giữa vector ảnh và 601 vector text. A thấp khi ít từ chiếm đa số xác suất. Với cùng danh sách photo đã chọn ở đầu ra, đo A ở mỗi độ sâu rồi trừ trung bình tất cả photo trong lớp tại chính độ sâu đó. Phép này giữ cố định danh sách khi đo thay đổi của A. Tách riêng chênh lệch A giữa một sketch và photo nguồn, kể cả khi cả hai dùng cùng template photo.

[When Modality Gap Reduction Fails](https://arxiv.org/pdf/2609.01103) đo độ tập trung dự đoán vào một số lớp qua Gini và đếm nơi đến của dự đoán sai. Trong SBIR, cần phân biệt lớp, hàng photo cụ thể trong lớp và từ được CLIP ưu tiên. Ba biến có thể thay đổi khác nhau. Phần mở rộng ở đây nằm ở đối chiếu cùng hàng photo qua hai bản vẽ khác nguồn và qua hai đường đọc. Không nhận chỉ số giao danh sách hay hiện tượng một ứng viên có sức hút chung là đóng góp mới.

## Kết quả

![Mức trùng sau khi trừ ngẫu nhiên và độ tập trung từ qua 25 trạng thái](depth.png)

### Ưu tiên giống nhau đến đâu?

Mỗi ô là Ext-1 / Ext-2. Bảng dùng R đã hiệu chỉnh, không phải tỷ lệ phần trăm. Hai cột cuối là xác suất có mặt trong 10 vị trí đầu **sau khi giới hạn trong lớp**, nhân 100. Bản vẽ khác lấy ngẫu nhiên trong số các sketch cùng lớp nhưng khác nguồn.

| Đầu đọc | R với chính nó | R với WG | Chọn nguồn của mình (%) | Bản vẽ khác chọn nguồn đó (%) |
|---|---:|---:|---:|---:|
| N | 0,469 / 0,502 | 0,085 / 0,075 | 3,075 / 2,820 | 1,574 / 1,359 |
| W | 0,464 / 0,399 | 0,125 / 0,105 | 2,003 / 3,214 | 1,333 / 2,209 |
| G | 0,216 / 0,200 | 0,162 / 0,142 | 5,607 / 5,877 | 1,691 / 1,688 |
| WG | 0,236 / 0,196 | 0,236 / 0,196 | 4,105 / 5,057 | 1,511 / 1,844 |

**Dự đoán 1 không đạt.** Hiệu R(W,WG) − R(G,WG) là −0,037 [−0,080, 0,012] / −0,036 [−0,074, 0,004]. Chỉ 6/25 và 4/21 lớp cho hiệu dương. Khi bỏ từng lớp khỏi phép tổng hợp, dấu trung bình vẫn âm. Khoảng bootstrap chứa 0 nên chưa thể khẳng định thứ tự khi đổi sang tập lớp mới. G gồm cả text lẫn ảnh và hệ số hiệp phương sai. Không thể quy riêng kết quả này cho nhánh ảnh–ảnh.

Có hai cách kiểm tra thêm.

- R(N,W) chỉ **0,0148 / 0,0048** trong khi R(W,G) là 0,0476 / 0,0417. Chia R(P,Q) gộp cho căn tích hai mức tự lặp tương ứng cho 0,032 / 0,011 ở N với W. Ở W với WG là 0,378 / 0,377 và ở G với WG là 0,719 / 0,715. Tỷ số này là mô tả bổ sung, không giả định nó là hệ số tương quan.
- Nếu cùng một sketch chọn ở hai đầu đọc, mức trùng G với WG cao hơn khi dùng hai sketch khác nguồn thêm **0,358 / 0,384**. Ở W với WG phần tăng là 0,179 / 0,212. Giữ cùng hỗn hợp lớp cho phép so sánh này. Sự trùng danh sách khi thấy cùng sketch gồm cả phần tín hiệu riêng của bản vẽ.

### Khác biệt về độ sâu

| Trạng thái | R với WG khi đọc cả hai phía bằng cosine | A nhóm WG trừ lớp | A sketch trừ nguồn khi cùng dùng template photo |
|---|---:|---:|---:|
| Attention 7 | 0,0439 / 0,0396 | +0,0110 / +0,0053 | +0,0165 / +0,0190 |
| MLP 10 | 0,0678 / 0,0565 | +0,0069 / +0,0021 | +0,0352 / +0,0346 |
| Attention 11 | 0,0692 / 0,0691 | −0,0013 / −0,0039 | +0,0650 / +0,0660 |
| MLP 11 | 0,0568 / 0,0667 | +0,0013 / −0,0010 | +0,0643 / +0,0667 |
| Attention 12 | 0,0888 / 0,0839 | −0,0653 / −0,0454 | +0,1387 / +0,1668 |
| MLP 12 | 0,0850 / 0,0755 | −0,0738 / −0,0527 | +0,1458 / +0,1800 |

**Dự đoán 2 đạt.** Ở đầu ra, A của nhóm WG thấp hơn cả lớp 0,0738 [0,0567, 0,0922] / 0,0527 [0,0237, 0,0789]. Riêng bước attention 12 hạ hiệu A 0,0667 [0,0484, 0,0865] / 0,0445 [0,0227, 0,0657]. Khoảng cách giữa hai logit lớn nhất cũng đổi. Ngay sau attention 12, photo trong danh sách WG có khoảng cách hai từ đầu lớn hơn trung bình lớp 0,742 / 0,375 ở thang logit gốc. Dùng phân bố photo sau phản chiếu vẫn thấy chênh lệch A cuối âm, −0,0758 / −0,0507.

**Dự đoán 3 chỉ đúng về dấu.** R(N,WG) cuối có khoảng 95% [0,058, 0,121] / [0,056, 0,101]. Nhưng sau MLP 10 chỉ còn 20,2% / 25,1% giá trị cuối được bổ sung theo hiệu hai đầu mút. R ở MLP 10 vượt nửa giá trị cuối 0,0253 [0,0118, 0,0394] / 0,0188 [0,0061, 0,0322]. Cố định một phía ở đầu ra và thay độ sâu phía kia, cả bốn so sánh vẫn cho hiệu trung bình dương. Khoảng của đối chứng chỉ thay photo ở Ext-1 chứa 0.

Nếu đánh dấu trạng thái sớm nhất mà từ đó chỉ số luôn đạt ít nhất nửa giá trị cuối, kết quả ở cả hai split là **attention 7 cho R và attention 12 cho độ giảm A**. Đây là mô tả sau khi đã quan sát đường cong. Không dùng mốc này để chọn lớp. Tại attention 7, tỷ lệ photo nguồn thắng một photo khác cùng lớp chỉ là 26,99% / 29,63%. Mức trùng với danh sách cuối xuất hiện sớm chưa đủ để nhận diện đúng vật thể.

## Phạm vi và tái lập

Hai T4 Kaggle, CLIP ViT-B/32 đóng băng, một ảnh RGB gốc cho mỗi descriptor, 4.096 photo seen, k = 601 và β giữ như cấu hình khóa. Đánh giá 14.179 / 12.694 sketch trên 17.100 / 12.552 photo theo thứ tự chuẩn, gồm 12 / 47 dòng trùng byte sau lần đầu. Giữ cả một mốc seen trùng byte với tệp đánh giá. mAP WG chạy lại đạt 76,96394 / 75,49845 với 417 / 494 lượt đúng ảnh nguồn trong top 10 toàn gallery. Các số trong bảng ở trên chỉ là chẩn đoán trong lớp. Không chọn cấu hình, không chấm TU.

[Mã đọc và tính R](../../../tf_sbir/photo_preference_depth.py) · [Ext-1](results/depth-sketchy_1.json) · [Ext-2](results/depth-sketchy_2.json) · [Thử tách hai đường của thông điệp patch cuối](paths.md)

```powershell
python -m pytest tests/test_photo_preference_depth.py -q
python -m experiments.photo_preference_depth.verify
python -m experiments.photo_preference_depth.sensitivity
python -m experiments.photo_preference_depth.figure
```
