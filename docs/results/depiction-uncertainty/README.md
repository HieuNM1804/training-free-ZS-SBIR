# Một sketch cho biết những cặp từ nào sẽ đổi điểm khi vẽ lại

Trong tám từ được CLIP xếp đầu cho mỗi sketch, có 28 cặp. Từ 49 patch của chính sketch, ước lượng phương sai của chênh lệch hai điểm từ trước softmax. Sau khi hoàn thành dự đoán, đo bình phương thay đổi của cùng chênh lệch trên mọi bản vẽ khác của cùng photo nguồn. Dự đoán xếp đúng một phần các cặp dễ thay đổi ở cả hai split Sketchy. [Mã phép đo](../../../experiments/depiction_uncertainty/targets.py)

| Tương quan Spearman trong từng sketch, sau đó lấy trung bình | Ext-1 | Ext-2 |
|---|---:|---:|
| Phương sai từ patch và thay đổi thực tế | 0,4075 | 0,4216 |
| Chỉ dùng khoảng cách giữa hai vector từ | 0,2785 | 0,3071 |
| Chia cả phương sai và thay đổi thực tế cho bình phương khoảng cách giữa hai từ | 0,3341 | 0,3405 |
| Cùng phép chia, tráo trục embedding của mọi patch trước khi dự đoán | 0,0033 | 0,0070 |

Phép tráo dịch vòng 137 tọa độ, giữ nguyên độ dài và quan hệ giữa các vector patch. Khoảng bootstrap 95% theo lớp cho chênh lệch giữa hai hàng cuối là từ 0,3034 đến 0,3574 trên Ext-1 và từ 0,3042 đến 0,3645 trên Ext-2. Có 14.178/14.179 và 12.694/12.694 sketch có ít nhất một bản vẽ khác của cùng photo. Tất cả sketch đều có photo nguồn trong gallery. Điều kiện ghép là mã photo trong tên tệp. Phép đo xác định cặp từ nào dễ đổi chênh lệch điểm. Dự đoán từ nào sẽ thắng trên bản vẽ mới là một bài toán khác. [Chẩn đoán và khoảng tin cậy](diagnostics.json)

## Ảnh hưởng lên truy hồi

| Cấu hình một sketch | Ext-1 mAP@all | Ext-2 mAP@200 |
|---|---:|---:|
| Phân bố từ CLIP gốc × trung bình cosine B1 và cosine patch | 76,1280 | 73,0021 |
| Phân bố từ đọc qua các hướng value của patch × cùng điểm B1–ảnh | 75,9492 | 73,9484 |
| Cùng phân bố từ qua patch × chỉ cosine ảnh–ảnh | 75,6595 | 74,0567 |
| Tích phân gần đúng phân bố từ theo phương sai chênh lệch × cosine ảnh–ảnh | 75,7350 | 73,5610 |
| Giữ thứ tự từ CLIP, điều chỉnh nhiệt độ để khớp entropy của hàng trên | 75,8793 | 73,7010 |
| Dùng ảnh hưởng từ và thị giác tại cùng patch của sketch, cosine có B1 | 75,6485 | 73,9852 |
| Phân bổ lại các hạng cùng patch, bảo toàn hai phân bố biên, cosine có B1 | 75,9555 | 73,9436 |

B1 trong hai hàng đầu giữ toàn bộ 601 từ, β = 10. Cosine text–photo dùng phép chuẩn hóa đối ngẫu theo 4.096 photo seen. Cosine ảnh–ảnh dùng hai vector patch chuẩn hóa theo cùng tập mốc. Mỗi ảnh chạy qua CLIP một lần. Các hướng value đến từ 49 vị trí của block cuối. Khi có B1, điểm là tích giữa độ đồng thuận 601 từ và trung bình hai cosine. [Từng cấu hình và precision](comparison.csv)

Trong phép phân bổ lại, hai tín hiệu từ và ảnh vẫn có đúng phân bố biên của công thức độc lập. So với kết hợp độc lập, thay đổi mAP của cấu hình có B1 là +0,0063 điểm trên Ext-1 và −0,0048 điểm trên Ext-2. Hai khoảng bootstrap 95% theo lớp đều chứa 0. Biểu diễn tensor có thể được tính theo từng ảnh. Biến thể cosine còn chuẩn hóa độ dài của vector patch của sketch sau khi gán trọng số từ của photo đang so. Mỗi điểm chỉ phụ thuộc vào đúng cặp sketch và photo đó. [Bảng đối chứng theo vị trí](diagnostics.json)

## Dự đoán phân bố từ của một ảnh khác

Log loss đo bằng nat, thấp hơn là tốt hơn. Phân bố đích cho một bản vẽ khác là trung bình dự đoán CLIP trên toàn bộ bản vẽ còn lại của cùng photo. Đích cho photo nguồn lấy từ chính photo đã ghép bằng ID.

| Cấu hình và đích dự đoán | Ext-1 | Ext-2 |
|---|---:|---:|
| Phân bố từ qua hướng value, dự đoán bản vẽ khác | 4,6780 | 4,8507 |
| Chỉ khớp entropy, dự đoán bản vẽ khác | 4,3592 | 4,5407 |
| Phân bố từ qua hướng value, dự đoán photo nguồn | 4,1582 | 4,2328 |
| Chỉ khớp entropy, dự đoán photo nguồn | 3,9249 | 4,0172 |

Việc đọc qua các patch giúp xếp hạng Ext-2 trong một số cấu hình, đồng thời làm tăng log loss ở cả hai đích. Phương sai cặp từ dự đoán được độ bất ổn. Cách chuyển phương sai đó thành xác suất 601 từ hiện vẫn thua đối chứng chỉ khớp entropy. Công thức tích phân gần đúng dùng phương trình 11 và phép tái chuẩn hóa trong công trình Gaussian–softmax. Hiệp phương sai ở đây được ước lượng từ patch của một lần suy luận. [Lu, Ie và Sha](https://arxiv.org/pdf/2006.07584) · [Mã ước lượng](../../../tf_sbir/depiction_uncertainty.py)

## Thay đúng phần thị giác bằng thông tin từ photo nguồn

Giữ nguyên phân bố từ của sketch, cosine B1 và toàn bộ gallery. Chỉ thay vector ảnh–ảnh phía truy vấn. Ở đây cần biết photo nguồn hoặc nhãn thật để chọn vector thay thế. Mọi điểm trong bảng được tính trên đủ các dòng của gallery, kể cả photo nguồn.

| Vector ảnh–ảnh dùng ở phía truy vấn | Ext-1 mAP@all | Ext-2 mAP@200 |
|---|---:|---:|
| Chính sketch, đủ điều kiện truy hồi độc lập | 75,9492 | 73,9484 |
| Photo nguồn của sketch | 83,2668 | 83,0351 |
| Photo của vật thể khác trong cùng lớp | 83,7418 | 83,3643 |
| Photo thuộc lớp khác | 72,3056 | 71,7038 |

Thay bằng photo nguồn làm tăng 7,32 điểm trên Ext-1, với khoảng bootstrap 95% theo lớp từ 5,73 đến 9,06 điểm. Ext-2 tăng 9,09 điểm, với khoảng từ 6,88 đến 11,38 điểm. Photo của vật thể khác cùng lớp cho mức tăng tương tự. Đây là bằng chứng còn sai lệch giữa đặc trưng thị giác của sketch và các photo cùng lớp. Chỉ riêng cosine ảnh–ảnh trên Ext-2 đạt 65,13 khi dùng sketch và 93,25 khi dùng photo nguồn. [Các điểm theo truy vấn](evidence.zip) · [Bảng điểm đánh dấu các hàng dùng thông tin ghép cặp](comparison.csv)

## Kiểu biến thiên có mang thông tin về vật thể không?

Có thể hỏi một sketch dự đoán được gì về quan hệ giữa embedding CLIP toàn ảnh và vector patch của các bản vẽ còn lại. Ước lượng một hiệp phương sai từ 49 vị trí của sketch. Giữ cố định các bản vẽ kiểm tra. Lần lượt thay sketch cung cấp hiệp phương sai. Trong mọi điều kiện, bỏ cả sketch ban đầu và sketch đối chứng cùng nguồn khỏi nhóm dùng để chấm dự đoán. Có 14.008 và 12.694 truy vấn còn ít nhất hai bản vẽ kiểm tra trên hai split.

| Sketch cung cấp hiệp phương sai | Ext-1 | Ext-2 |
|---|---:|---:|
| Chính sketch | −1,543 | −1,641 |
| Bản vẽ khác của cùng photo nguồn | −1,539 | −1,655 |
| Vật thể khác trong cùng lớp | −2,292 | −2,606 |
| Lớp khác | −4,971 | −4,873 |
| Chính sketch, bỏ liên hệ giữa hai nhánh nhưng giữ hiệp phương sai riêng của từng nhánh | −3,943 | −4,001 |

Đơn vị là mức thay đổi log mật độ Gaussian trung bình, tính bằng nat so với hiệp phương sai đơn vị trong cùng hệ tọa độ photo seen. Số lớn hơn biểu thị khả năng dự đoán tốt hơn. Mốc đơn vị đạt 0 và cao hơn mọi hàng. Điều thí nghiệm xác nhận là cấu trúc phụ thuộc giữa hai nhánh có tính đặc thù theo nội dung. Trên Ext-2, chính sketch tốt hơn sketch khác lớp 3,23 nat và tốt hơn mô hình bỏ liên hệ giữa hai nhánh 2,36 nat. Lợi thế so với bản vẽ khác của cùng photo chỉ 0,014 nat. [Chẩn đoán, đối chứng và khoảng tin cậy](diagnostics.json)

Khi dùng hiệp phương sai nói trên để kéo trực tiếp hai embedding của sketch về phân bố photo seen, cấu hình có B1 đạt 74,4114 / 73,0084. Đặc trưng ảnh–ảnh lấy trực tiếp tích ngoài của hai nhánh tại các patch cũng có thông tin theo lớp. Trên Ext-2, cosine trung bình đạt 0,229 với photo nguồn, 0,224 với photo khác cùng lớp và 0,126 với photo khác lớp. Khi thêm đặc trưng này vào nhánh ảnh ban đầu, mAP đạt 75,9498 / 73,9486. Hai khoảng bootstrap theo lớp cho mức tăng so với đối chứng ban đầu đều chứa 0. [Kết quả đầy đủ](comparison.csv)

## Dùng độ tương thích của phân bố khi truy hồi

Mỗi sketch và mỗi photo cung cấp một phân bố Gaussian từ 49 patch. Mã sử dụng 16 trục CLIP toàn ảnh và 16 trục patch xác định trước từ 4.096 photo seen. Với mỗi cặp, lấy hàm mũ của âm phân kỳ KL từ phân bố photo đến phân bố sketch, rồi nhân với điểm B1–ảnh đã có. Phép tính chỉ cần hai ảnh đang so. Chọn giữa hiệp phương sai của một vị trí và của trung bình các vị trí trên hai pilot Sketchy.

| Cấu hình | Ext-1 mAP@all | Ext-2 mAP@200 |
|---|---:|---:|
| B1–ảnh và đồng thuận từ, trước khi dùng phân bố | 75,9492 | 73,9484 |
| Gaussian chung cho embedding toàn ảnh và patch | 75,9079 | 74,1229 |
| Giữ riêng hai hiệp phương sai biên | 75,9310 | 74,0863 |
| Tráo liên hệ theo vị trí ở phía photo | 75,9272 | 74,0916 |
| Đảo dấu toàn bộ liên hệ ở phía photo, giữ phổ trị riêng | 75,8868 | 74,1216 |

Cấu hình Gaussian chung đạt trung bình 75,0154. Ext-2 còn thiếu 0,8771 điểm. Trên Ext-2, mức tăng so với điểm ban đầu là 0,1745 điểm, khoảng bootstrap 95% theo lớp từ 0,0056 đến 0,3267. So với đối chứng đảo dấu, mức tăng chỉ 0,0012 điểm, khoảng từ −0,0352 đến 0,0435. Vì vậy, phép so sánh với điểm ban đầu chưa đủ để quy lợi thế truy hồi cho dấu của phần hiệp phương sai giữa hai nhánh. [Ablation đầy đủ](comparison.csv)

Đã chạy lại cấu hình này và đối chứng trên hai GPU đổi nhiệm vụ cho nhau. Lượt kiểm tra gọi trực tiếp evaluator KD-SBIR cho từng sketch. Precision tương ứng là 78,4109 P@100 và 72,3363 P@200. Sai khác tuyệt đối lớn nhất so với mảng AP và precision đã lưu là 2,99 × 10⁻⁷ trên Ext-1 và 2,39 × 10⁻⁷ trên Ext-2. [Biên bản chấm lại và checksum mã](canonical-density.json)

## Thử khôi phục hướng thị giác của photo từ B1

Mỗi sketch chọn tám từ đứng đầu của B1. Điểm CLIP của 4.096 photo seen trên các từ đó xác định một không gian con có bảy hướng tương phản. Trong biến thể xoay, lấy phần vector thị giác nằm trong không gian con này. Giữ độ dài của phần đó và đổi hướng về hình chiếu của các điểm mà B1 dự đoán cho photo mốc. Thành phần trực giao giữ đúng giá trị ban đầu. Bản dùng độ đồng thuận từ làm đích thay dãy điểm B1 bằng mức khớp từ với từng photo mốc. Ảnh nguồn chỉ xuất hiện sau khi chấm xong, để kiểm tra vector có thực sự tiến gần photo cần dự đoán hay không.

| Phương án | Ext-1 mAP@all | Ext-2 mAP@200 | Cosine tới photo nguồn, Ext-1 | Cosine tới photo nguồn, Ext-2 |
|---|---:|---:|---:|---:|
| Vector thị giác ban đầu | 75,9492 | 73,9484 | 0,3121 | 0,2680 |
| Xoay về điểm B1 trên các photo mốc | 75,8597 | 73,8862 | 0,2971 | 0,2581 |
| Xoay về độ đồng thuận từ trên các photo mốc | 75,8555 | 73,9054 | 0,2996 | 0,2586 |

Cả hai đích lựa chọn trên pilot đều làm vector xa photo nguồn hơn ở cả hai split. Thí nghiệm có thêm đối chứng xoay cùng góc, tráo danh tính mốc, xóa phần hình chiếu và thay toàn bộ vector. Kết quả bác bỏ giả thuyết rằng các hướng xác định theo cách này khôi phục đúng hình học của photo nguồn. [Bảng kết quả](comparison.csv) · [Cosine theo đích và đối chứng](diagnostics.json)

Các mô hình truy hồi xác suất và phép gộp tích ngoài tại từng vị trí đã có tiền lệ. Phần riêng của thí nghiệm này là dùng một lần mã hóa CLIP để dự đoán những thay đổi trên các bản vẽ thật đã giữ lại, rồi thay đúng nguồn hiệp phương sai và đúng liên hệ giữa hai nhánh. Hiệu quả của cách dùng phát hiện đó để tăng mAP vẫn cần được chứng minh trên cấu hình cố định và dữ liệu chuyển giao. [Chun và cộng sự, PCME](https://openaccess.thecvf.com/content/CVPR2021/papers/Chun_Probabilistic_Embeddings_for_Cross-Modal_Retrieval_CVPR_2021_paper.pdf) · [Lin và cộng sự, bilinear CNN](https://arxiv.org/abs/1504.07889)

## Phạm vi và bằng chứng

Hai split Sketchy dùng để phát triển và lựa chọn phương pháp. Ext-1 có 14.179 sketch và 17.100 photo. Ext-2 có 12.694 sketch và 12.552 photo. Hai split giao nhau ở 4 lớp, 2.231 đường dẫn sketch và 2.205 đường dẫn photo. Mỗi dòng chuẩn tham gia chấm trong split của nó, kể cả 12 và 47 dòng photo trùng byte. Cả 4.096 mốc seen đều được giữ. TU-Berlin đang chờ khóa cấu hình. Các phép đo với nhiều bản vẽ hoặc photo đã biết cùng lớp chỉ chạy ở bước chẩn đoán. [Hình so sánh và khoảng tin cậy](redraw-diagnostics.pdf)

Gói Kaggle gồm 13 nghiên cứu đã chạy đủ hai split, 164 hàng điểm truy hồi, AP và precision theo từng truy vấn, các phép đo dự báo, seed 42 và SHA-256 của mã nguồn. Có 8 hàng dùng ghép cặp hoặc nhãn thật để tính điểm. Chưa có cấu hình truy hồi độc lập đạt 75 trên từng split. SHA-256 của gói là `2080b18bfb2a1e3007329dc817438f002a0319df2bff62316e879adad7a31e9f`. [Gói bằng chứng](evidence.zip) · [Biên bản đối chiếu](audit.json)

Để tái lập, dùng commit `4c8e5a9` làm nền rồi chép mã thực thi từ thư mục `source/<tên nghiên cứu>` của ZIP lên checkout tương ứng. Các chương trình dùng cache và thứ tự manifest của benchmark trong báo cáo trước. Các hướng có sàng lọc cấu hình đi kèm bảng pilot và quyết định chọn trên Sketchy. Gói lưu kết quả full của từng nghiên cứu trên cả hai split. [Nhánh nền và giao thức](https://github.com/HieuNM1804/training-free-ZS-SBIR/blob/4c8e5a9cfa93461be6882bba09bb7b78177ed6fa/docs/results/query-cue-dependence/README.md)
