# Hiệu chỉnh mức ưu tiên photo theo từ có giúp phân biệt vật thể?

**Cả hai pilot đều không đạt điều kiện chạy toàn bộ.** Chuyển từ một trung bình theo từ sang hai mốc khác dòng giúp ước lượng độ lệch trung bình tốt hơn trên nửa mốc còn lại. mAP trung bình trên hai split giảm nhẹ và số lần trúng ảnh mẫu ở top 10 cũng không tăng. Giữ cấu hình trước.

## Giả thuyết và đối chứng

Ảnh mẫu đánh bại ít đối thủ cùng lớp hơn trong [bản kết hợp với từ](../redistribution-text-transfer/rank-audit.md) so với B1. Có thể một photo gần đại diện chung của một từ vừa có xác suất từ cao vừa được lợi ở nhánh thị giác, tạo ưu tiên lặp. [Localized Centering](https://cdn.aaai.org/ojs/9629/9629-13-13157-1-2-20201228.pdf) dùng mức gần tâm lân cận để xử lý hiện tượng một ứng viên thường xuyên đứng cao. [Querybank Normalisation](https://arxiv.org/abs/2112.12777) dùng truy vấn tham chiếu. Phép thử này dùng 4.096 photo seen không nhãn, tạo tâm thị giác trong từng từ rồi đặt hiệu chỉnh ngay bên trong tổng trùng từ.

Với mỗi từ w, mốc i có vector thị giác đơn vị vᵢ và trọng số aᵢ bằng xác suất w của photo i chia cho tổng xác suất w trên tập mốc. Tính μ = Σaᵢvᵢ. Đối với photo ứng viên có vector y, dự đoán lợi thế d(w,y) = μᵀy − ‖μ‖². Mỗi hạng của tổng điểm từ ban đầu là p(w)r(w)L(T + xᵀy)/2, trong đó p và r là xác suất hai phía, T là nhánh B1, L là hệ số hiệp phương sai, x là vector thị giác sketch. Trừ p(w)r(w)Ld(w,y)/2. Không dùng lớp, ID nguồn hoặc thống kê gallery. Khi lấy kỳ vọng theo đúng aᵢ trên mốc, d có trung bình 0. Giả định cần kiểm tra là trung bình đặc trưng photo cũng dự báo đúng phần bị lặp ở sketch.

## Vì sao dùng hai dòng tham chiếu?

Giá trị ‖μ‖² gồm cả các lần rút hai lần cùng dòng với xác suất Σaᵢ². Số mốc hiệu dụng 1/Σaᵢ² có trung vị 35,92, nhỏ nhất 1,96 và lớn nhất 417,20. Tương quan giữa ‖μ‖² và Σaᵢ² là 0,717. Giữ nguyên **mọi dòng mốc**, tính kỳ vọng của vᵢᵀ(y−vⱼ) theo xác suất aᵢaⱼ với i và j là hai chỉ số khác nhau. Nếu hai dòng trùng nội dung, cặp giữa chúng vẫn có đủ trọng số. Không so byte và không lọc photo.

```text
Z = 1 − Σaᵢ²
s = Σaᵢ(1−aᵢ)vᵢ / Z
c = (‖μ‖² − Σaᵢ²‖vᵢ‖²) / Z
d₂(w,y) = sᵀy − c
```

Kiểm tra thay đổi của d bằng cách ước lượng từ mốc chẵn rồi đo độ lệch trung bình ở mốc lẻ, và ngược lại. Cả hai dùng cùng hệ tọa độ đã chuẩn hóa từ 4.096 mốc. Chỉ phần ước lượng d được tách hai nửa. Tính trung bình đều trên 601 từ và hai chiều. Độ lệch tuyệt đối trung bình giảm từ 0,06544 xuống 0,01616. Có 85,36% trường hợp cải thiện. Hai split dùng cùng một ngân hàng nên chỉ có **một** phép kiểm tra mốc.

| Thay đổi riêng trên nhánh thị giác của bản khóa | mAP Ext-1 / Ext-2 | Thắng nội lớp, % | Trúng mẫu top 10 | Trượt toàn bộ top K |
|---|---:|---:|---:|---:|
| Không thay | 77,124 / 76,355 | 62,418 / 60,703 | 23 / 21 | 58 / 35 |
| Dùng một tâm chung | 77,126 / 76,356 | 62,425 / 60,714 | 22 / 22 | 58 / 35 |
| Tâm theo từ, tráo vector mốc | 76,463 / 76,280 | 62,049 / 60,280 | 22 / 23 | 63 / 36 |
| Tâm theo từ, bỏ hạng hằng ‖μ‖² | 75,480 / 75,204 | 63,713 / 61,802 | 21 / 17 | 43 / 26 |
| Tâm theo từ, đủ hai hạng | 77,288 / 76,119 | 62,822 / 60,910 | 23 / 19 | 56 / 31 |
| Hai dòng, tráo vector mốc | 77,111 / 76,336 | 62,358 / 60,713 | 21 / 23 | 58 / 36 |
| Hai dòng, đủ hai hạng | 77,375 / 75,932 | 63,227 / 61,151 | 22 / 19 | 50 / 28 |

So với bản khóa, trung bình đều của hai thay đổi mAP là −0,035 ở cách một tâm và −0,086 ở cách hai dòng. Điều kiện định trước đòi hỏi đồng thời tăng mAP và xác suất thắng nội lớp trung bình so với cả điểm gốc lẫn đối chứng tráo. Dự báo tốt hơn mức ưu tiên của photo trên tập seen không đủ để quyết định cần trừ bao nhiêu trên miền sketch. Không dò hệ số và không chấm TU.

## Tái lập

Hai T4 Kaggle, seed 42, mỗi ảnh một lần đọc gốc, 800 / 672 sketch pilot băm trước, đầy đủ 17.100 / 12.552 dòng photo kể cả dòng trùng. mAP@all / mAP@200 và K = 100 / 200. Đối chiếu từng hàng gốc với kết quả đã khóa. Mã lưu ban đầu của lần chạy hai dòng dùng trùng khóa `intercept` cho hệ số và bảng chấm đối chứng. Đã lưu lại mã cũ để kiểm tra checksum và chạy lại cả hai split với khóa `reference_intercept` riêng, kiểm tra không ghi đè trường. Các mảng đã lưu từ lượt trước được đối chiếu từng phần tử.

[Phép tính tâm](../../../tf_sbir/conditional_photo_offset.py) · [Hai dòng](../../../tf_sbir/paired_photo_offset.py) · [Mã pilot](../../../experiments/conditional_photo_offset/study.py) · [Mã chạy lại](../../../experiments/conditional_photo_offset/paired.py) · [Kết quả và cấu hình](results/)

```powershell
python -m experiments.conditional_photo_offset.verify
python -m pytest tests/test_conditional_photo_offset.py -q
```
