# B1 và ảnh–ảnh phụ thuộc vào từng bản vẽ như thế nào?

Hai bản vẽ trong Sketchy có thể cùng lấy một photo làm mẫu. Khi ghép phân bố 601 từ của bản vẽ thứ hai với điểm truy hồi của bản vẽ thứ nhất, mAP tăng trên cả hai split. mAP riêng của nhánh từ giữ nguyên sau phép hoán vị. Thay đổi đến từ cách hai tín hiệu kết hợp trên từng truy vấn. Điều kiện ghép là ID ảnh nguồn ghi trong tên tệp. Phép đo không đối chiếu danh tính người vẽ.

## Phép đo có đối chứng trên các bản vẽ của cùng ảnh

Điểm gốc là **W × (0,75 B + 0,25 V)**. W là tích vô hướng giữa hai phân bố của CLIP trên 601 từ Open Images. B là cosine giữa truy vấn text B1 của sketch và embedding photo, sau phép chuẩn hóa đối ngẫu với 4.096 photo seen. V là cosine giữa hai vector patch sau chuẩn hóa từ cùng tập mốc. Cả B và V giữ giá trị gốc cho từng cặp sketch–photo trong suốt phép đo. Mỗi lần hoán vị chỉ thay phân bố 601 từ ở phía sketch.

| Bản vẽ cung cấp phân bố từ | Ext-1 mAP@all | Ext-2 mAP@200 |
|---|---:|---:|
| Chính sketch truy vấn | 75,6030 | 72,5903 |
| Bản vẽ khác của cùng ảnh nguồn | 78,8327 | 76,2074 |
| Bản vẽ của ảnh nguồn khác trong cùng lớp | 80,2946 | 77,4877 |
| Bản vẽ khác lớp, đối chứng âm | 17,4851 | 7,4374 |

Hai hàng giữa là trung bình bốn hoán vị xác định trước. Mọi truy vấn và mọi ứng viên vẫn tham gia chấm điểm. Có 14.178/14.179 sketch trên Ext-1 và 12.694/12.694 trên Ext-2 có bản vẽ khác cùng nguồn để hoán vị. Sketch đơn lẻ trên Ext-1 giữ phân bố gốc. Với lần hoán vị được kiểm tra từng truy vấn, sai khác tối đa của AP và precision của nhánh từ so với chính bản vẽ cho phân bố bằng 0 trên cả hai split. Thay phân bố của sketch bằng phân bố của bản vẽ cùng ảnh làm mAP tăng 3,23 và 3,62 điểm. Khoảng bootstrap 95% theo lớp cho hai mức tăng là từ 2,82 đến 3,64 điểm trên Ext-1 và từ 2,83 đến 4,47 điểm trên Ext-2. Đối chứng âm dùng một hoán vị. [Mã tạo hoán vị và kiểm tra](../../../experiments/query_cue_dependence/crossover.py) · [Số liệu theo split](diagnostics.json)

Các phép ghép cần danh tính ảnh nguồn hoặc lớp thật của tập đánh giá. Chúng định vị lỗi tương tác trong công thức đang xét. Thuật toán nhận một sketch độc lập không có thông tin để chọn bản vẽ thay thế.

## Truy hồi từ một sketch

| Cấu hình | Ext-1 mAP@all | Ext-2 mAP@200 |
|---|---:|---:|
| B1 gốc, k = 16 và β = 30 | 67,6871 | 69,2927 |
| B1 cùng k và β kết hợp cosine patch chuẩn hóa | 71,5083 | 71,9932 |
| Đồng thuận từ nhân với điểm B1–patch, k = 601 và β = 10 | 75,6030 | 72,5903 |
| Đồng thuận từ nhân trực tiếp với cosine patch chuẩn hóa | 75,9907 | 73,3292 |
| Cùng công thức trên, hiệu chỉnh tương quan từ–ảnh từ 4.096 mốc seen | 76,0464 | 73,3775 |
| Đối chứng hoán vị điểm giữa các photo mốc khi ước lượng tương quan | 76,0082 | 73,4080 |
| Dùng phân bố B1 cho cả điểm từ và điểm text, chia đều cosine text và cosine patch, k = 601 và β = 30 | 75,2663 | 73,0961 |
| Cùng công thức chia đều, k = 601 và β = 10 | 73,7800 | 73,8452 |
| Tính phân bố từ qua đóng góp của 49 patch của sketch, giữ điểm B1–patch | 75,3838 | 73,3372 |
| Cùng phép tính với hướng value của patch làm đối chứng | 75,5409 | 73,6996 |
| Giữ thứ tự từ gốc, chỉ khớp entropy của phân bố qua patch | 75,6335 | 72,7358 |

Hiệu chỉnh tương quan giữa từ và ảnh chỉ dùng photo seen. Cấu hình dùng đồng thuận từ và cosine patch chuẩn hóa đạt 76,0464 / 73,3775 sau khi hiệu chỉnh. Trong ba hàng này, 601 từ cung cấp điểm đồng thuận, còn cosine text–photo B1 vắng mặt. Hoán vị liên hệ giữa hai điểm ở các mốc cũng cho kết quả sát mức hiệu chỉnh. Hai hàng chia đều cosine sử dụng chính phân bố B1 làm trọng số cho cả truy vấn text lẫn phép khớp với phân bố từ của photo. Đổi β từ 30 xuống 10 giúp Ext-2 nhưng làm Ext-1 giảm 1,49 điểm. [Ước lượng tương quan](../../../tf_sbir/cue_copula.py) · [Ablation k và β](../../../experiments/query_cue_dependence/posterior.py)

Hai hàng phân rã patch và hướng value dùng một lần mã hóa ảnh. Các vector đến từ 49 vị trí sẵn có của ViT-B/32. Phép phân rã phân bổ chênh lệch giữa đầu ra đầy đủ và đầu ra khi bỏ thông điệp patch ở block cuối qua attention, MLP và các phép chuẩn hóa. Các thành phần cộng lại thành chênh lệch ban đầu với sai số tuyệt đối lớn nhất dưới 2,99 × 10⁻⁷ trên một phần tử trước khi nén. Trên Ext-2, dùng hướng value tăng 1,11 điểm so với điểm B1–patch có đồng thuận từ. Khoảng bootstrap 95% theo lớp của mức tăng là từ −0,71 đến 2,87 điểm. Khi so trực tiếp với phép phân rã chính xác, chênh lệch là 0,36 điểm, với khoảng từ −0,58 đến 1,26 điểm. Các số liệu này chưa xác lập được ưu thế của một cơ chế quy đóng góp cho patch. [Công thức và đối chứng](../../../tf_sbir/patch_logit_evidence.py) · [Bảng gồm các cấu hình, mAP và precision](comparison.csv)

## Điểm mù của B1

Ở k = 16 và β = 30, một dịch chuyển nhỏ trong embedding có thể làm thay đổi thông tin thị giác mà B1 vẫn tạo cùng truy vấn text. Thí nghiệm chọn một hướng khả thi trong không gian đặc trưng có thành phần trực giao với các hướng từ B1 đang dùng. Trên Ext-2, khi đặt góc quay 1° trong không gian đã chiếu, 10.362/12.694 sketch giữ nguyên tập từ được chọn, với sai khác lớn nhất của vector truy vấn dưới 6 × 10⁻¹⁶ trong nhóm đó. Đây là can thiệp trên embedding. Ở lượt truy hồi, chỉ dùng thành phần ảnh trực giao này làm giảm mAP so với giữ nguyên vector patch. [Mã phân tích](../../../experiments/text_bottleneck_fibers/study.py) · [Số liệu theo truy vấn và đối chứng](evidence.zip)

## Phạm vi của đóng góp

Sự phụ thuộc giữa các bộ dự đoán khi hợp điểm đã được nghiên cứu trong phân loại. Phần kiểm chứng ở đây khai thác các bản vẽ độc lập của cùng ảnh nguồn để cố định nội dung, bảo toàn phân bố điểm của từng nhánh và đo tác động lên xếp hạng sketch–photo. Kết quả giới hạn ở công thức B1–ảnh và hai split Sketchy đã khảo sát. Bằng chứng hiện tại ủng hộ một phát hiện về lỗi truy hồi. Mức đóng góp của phương pháp cho hội nghị A* còn phụ thuộc vào một cách khắc phục cho từng sketch và đánh giá chuyển giao độc lập. [Kittler và cộng sự, kết hợp bộ phân loại](https://cmp.felk.cvut.cz/~matas/papers/kittler-pami98.pdf)

Phân tích đóng góp của patch trong CLIP và phép phân bổ chênh lệch kích hoạt đều có tiền lệ. Thí nghiệm bổ sung đối chứng giữ nguyên embedding trung bình của từng ảnh nhưng thay hướng đóng góp hoặc chỉ thay độ tập trung của phân bố từ. [Gandelsman và cộng sự, phân rã biểu diễn CLIP](https://arxiv.org/abs/2310.05916) · [Shrikumar và cộng sự, DeepLIFT](https://proceedings.mlr.press/v70/shrikumar17a.html)

## Dữ liệu và tái lập

Mã suy luận dùng OpenAI CLIP ViT-B/32 đóng băng, từ điển 601 từ, một ảnh gốc mỗi lần và các mốc photo seen chưa gắn nhãn. Mỗi sketch và mỗi photo được tính đặc trưng riêng. Các lần chạy dùng seed 42 trên Kaggle với hai GPU Tesla T4, mỗi GPU phụ trách một split hoặc một phần mã hóa. Ext-1 chấm 14.179 sketch trên 17.100 photo và Ext-2 chấm 12.694 sketch trên 12.552 photo. Giữ nguyên toàn bộ 12 và 47 dòng photo trùng byte tương ứng. Một trong 4.096 photo mốc có byte trùng với ảnh trong tập đánh giá. Dòng này vẫn được giữ theo manifest chính thức. Ở TU-Berlin, manifest gồm 2.130 sketch và 27.262 photo, kể cả 400 dòng photo trùng byte. Hai split Sketchy tham gia lựa chọn phương pháp. TU-Berlin dành cho lần đánh giá chuyển giao sau khi khóa cấu hình. [Kiểm tra tập mốc, thứ tự và số dòng](audit.json) · [Báo cáo trước](../baseline1-image-image-75/README.md)

Đợt này có 8 thí nghiệm đã chạy đủ hai split, với 139 hàng so sánh gồm cả đối chứng lặp lại. Chưa có cấu hình nhận một sketch nào đạt 75 đồng thời trên hai split. Cột `label_only_diagnostic` đánh dấu chính những hàng dùng dữ liệu ghép cặp hoặc nhãn thật để tính điểm. Chương trình kiểm tra trung bình của từng mảng AP và precision, checksum mã nguồn, số hàng và thứ tự theo manifest. SHA-256 của gói kết quả là `49e4ffd972729d315a6cc348cb8f3459eb2feb60a2023fd54edfe40171d849bb`. [Tải gói kết quả](evidence.zip) · [Đối chiếu từng lượt chạy](audit.json)

Mỗi nghiên cứu dùng cùng cây mã nguồn với thư mục chạy riêng dưới `/kaggle/working`. Tên thư mục là `text-bottleneck-fibers`, `patch-context-transport`, `patch-evidence-cancellation` và `query-cue-dependence`. Chuẩn bị cache và mốc theo báo cáo trước. Hai module `experiments.patch_context_transport.capture` và `experiments.patch_evidence_cancellation.capture` nhận `--worker 0` hoặc `--worker 1` để dựng từng nửa cache. Các module `study`, `posterior` và `copula_study` nhận `--phase pilot --split sketchy_1` hoặc `sketchy_2`, sau đó `--shortlist` và `--phase full`. Chạy `experiments.query_cue_dependence.crossover` cho từng split để tái tạo phép hoán vị. Gói ZIP chứa kết quả theo từng truy vấn, tên GPU và SHA-256 của mã nguồn tạo từng bảng. [Chương trình kiểm tra và xuất kết quả](../../../experiments/query_cue_dependence/bundle.py)
