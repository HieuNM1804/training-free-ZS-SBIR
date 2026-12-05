# Ghép truy vấn text với bằng chứng từ ảnh trong CLIP

Cấu hình được chọn trên 32 lớp seen dành 75% điểm cho Baseline 1 và 25% cho độ giống nhau giữa hai vector tổng đóng góp patch. Hai vector patch được tính riêng cho sketch và photo. Phép chiếu trực giao có một hàng đối chứng riêng trong bảng kết quả.

## Vì sao có cả phép chiếu lẫn tổng patch?

![Cùng một sketch gấu, trọng số attention trên 49 patch và góc thực giữa vector gốc với vector sau chiếu](two-readouts.png)

Xét sketch gấu đầu tiên trong danh sách seen đã cố định. Hình giữa cho biết 49 vùng của ảnh được CLS chú ý với trọng số nào, lấy trung bình 12 head để hiển thị. Từng head trong phép tính thật vẫn dùng trọng số riêng. Hình bên phải dùng hệ trục riêng của sketch này.

- **Phép chiếu** lấy vector ảnh chuẩn hóa $u$ và vector tham chiếu chuẩn hóa $r$ của cùng ảnh. Để tạo $r$, giữ nguyên 11 block đầu và đường tự chú ý của CLS, triệt thông điệp từ các patch vào CLS ở block 12, rồi chạy phần còn lại của block cùng đầu ra CLIP. Kết quả là $d=\mathrm{normalize}(u-(u\cdot r)r)$. Góc giữa $u$ và $d$ của sketch gấu là **71,09°**. Tích vô hướng giữa $d$ và $r$ có trị tuyệt đối dưới 0,000001. Với phần dư nhỏ dưới ngưỡng số học, mã giữ $u$.
- **Tổng đóng góp patch** đọc trực tiếp thông điệp mà 49 patch gửi vào CLS trong block 12. Mỗi patch có một vector giá trị và một trọng số attention cho từng head. Dùng các ma trận tuyến tính value/output và visual projection để đưa từng đóng góp sang không gian CLIP, cộng các đóng góp rồi chuẩn hóa. Việc cộng tường minh cả 49 vector của sketch gấu tái tạo đầu ra trong mã với sai số phần tử lớn nhất dưới $5\times10^{-8}$. Vector này cách $d$ **36,43°**.

Trên toàn tập seen, góc trung vị của $u$ so với $d$ là 69,28° ở sketch và 62,83° ở photo. Khoảng cách góc trung vị giữa vector patch và $d$ lần lượt là 35,24° và 41,68°. CLIP tự tính các trọng số và tham chiếu từ từng ảnh. Hai ảnh thường có tham chiếu khác nhau, vì vậy cosine giữa chúng có thể thay đổi sau phép chiếu. I-JEPA học một mạng dự đoán biểu diễn vùng đích từ vùng ngữ cảnh. Thí nghiệm ở đây đọc các vector sẵn có của CLIP đã đóng băng. [Mã tạo hình và số đo](../../../experiments/text_visual_fusion/directions.py) · [I-JEPA, CVPR 2023](https://ai.meta.com/research/publications/self-supervised-learning-from-images-with-a-joint-embedding-predictive-architecture/)

## Xếp hạng photo

Baseline 1 tính một truy vấn text từ 8 khái niệm được sketch chọn trong 601 từ cố định, dùng β = 30. Với từng photo, $s_T$ là cosine giữa truy vấn text và CLS gốc của photo. $s_P$ là cosine giữa vector tổng patch của sketch và vector tổng patch của photo. Thứ hạng chính thức dùng **$0{,}75s_T+0{,}25s_P$**. Có thể lập chỉ mục một vector 1.024 chiều cho mỗi photo và tính đúng thứ hạng đó bằng một cosine. [Mã API từ ảnh RGB](../../../tf_sbir/text_patch_retrieval.py) · [Giao thức](../../../experiments/text_visual_fusion/protocol.md)

## Kết quả

Mỗi ô ghi **mAP / precision** theo phần trăm. Ext-1 và TU dùng mAP@all, P@100. Ext-2 dùng mAP@200, P@200. Seen dùng mAP@all, P@100. Trong các hàng kết hợp dưới đây, nhánh ảnh chiếm 25% điểm.

| Phương pháp | Seen | Sketchy Ext-1 | Sketchy Ext-2 | TU-Berlin |
|---|---:|---:|---:|---:|
| Baseline 1, chỉ text | 57,04 / 57,55 | 66,65 / 71,01 | 68,44 / 66,78 | 68,07 / 72,80 |
| Chỉ CLS gốc | 24,45 / 27,60 | 30,16 / 41,41 | 36,18 / 33,66 | 29,09 / 46,36 |
| Chỉ phép chiếu, hai phía | 47,35 / 50,55 | 60,24 / 72,01 | 61,76 / 58,24 | 57,62 / 70,33 |
| Chỉ tổng patch, hai phía | 50,37 / 52,23 | 62,76 / 72,83 | 61,24 / 57,43 | 59,61 / 70,92 |
| B1 + CLS gốc | 56,37 / 56,98 | 66,33 / 71,88 | 69,26 / 67,04 | 68,20 / 73,80 |
| B1 + phép chiếu, hai phía | 57,50 / 58,09 | 69,49 / 75,31 | 70,64 / 68,35 | 69,84 / 75,35 |
| **B1 + tổng patch, hai phía** | 58,40 / 58,65 | 70,49 / 75,66 | 70,58 / 68,25 | 70,26 / 75,25 |
| B1 + patch ở sketch, CLS gốc ở photo | 58,00 / 58,39 | 69,24 / 74,27 | 70,09 / 67,97 | 69,89 / 74,78 |
| B1 + phép chiếu ở sketch, CLS gốc ở photo | 57,67 / 58,37 | 69,29 / 75,02 | 70,64 / 68,45 | 70,25 / 75,53 |

Mức tăng của cấu hình chính so với B1 và số truy vấn đổi kết quả top-1 như sau. Khoảng tin cậy 95% dùng bootstrap ghép cặp theo lớp.

| Tập | Δ mAP (điểm %) | Khoảng tin cậy 95% | Top-1 sai thành đúng | Top-1 đúng thành sai |
|---|---:|---:|---:|---:|
| Seen | +1,36 | +0,15 đến +2,58 | 106 | 53 |
| Sketchy Ext-1 | +3,84 | +1,00 đến +7,05 | 1.025 | 242 |
| Sketchy Ext-2 | +2,13 | −1,25 đến +6,07 | 783 | 453 |
| TU-Berlin | +2,19 | −0,10 đến +4,94 | 152 | 53 |

Mức tăng mAP so với B1 có khoảng tin cậy nằm trên 0 ở Ext-1. Khoảng tin cậy còn bao gồm 0 ở Ext-2 và TU-Berlin. So trực tiếp hai nhánh thị giác cùng tỷ trọng 25%, tổng patch hơn phép chiếu 1,00 điểm trên Ext-1, kém 0,06 điểm trên Ext-2 và hơn 0,42 điểm trên TU-Berlin.

Với nhánh patch hai phía, đặt tỷ trọng ảnh 50% cho 69,34 / 67,97 / 68,09% mAP trên Ext-1 / Ext-2 / TU. Tăng lên 75% cho 66,19 / 64,43 / 64,03%. Quy tắc tăng tỷ trọng ảnh khi các vector từ phân tán cho 67,21 / 65,14 / 66,06%. Loại các hướng của tám từ khỏi vector ảnh ở mức 50% cho 65,54 / 64,46 / 63,75%. Khi dịch vòng tọa độ sketch và giữ tỷ trọng ảnh 25%, mAP còn 66,15 / 67,69 / 66,66%. Các kết quả này cho thấy thành phần có ích phụ thuộc vào sự tương ứng giữa các tọa độ sketch và photo. [Toàn bộ cấu hình và điểm](ablation.csv)

## Bằng chứng khi điểm text gần bằng nhau

Với từng sketch, lấy một photo đúng lớp có điểm Baseline 1 nằm giữa hai photo sai lớp, một ảnh ở mỗi phía, chênh lệch tối đa 0,005 cosine. Loại photo nguồn của sketch trên hai split Sketchy. Theo cách ghép, text thắng đúng một trong hai phép so sánh. Trên cùng những bộ ba này, điểm so sánh patch thuần thị giác ưu tiên photo đúng với tần suất dưới đây, lấy trung bình theo sketch.

| Tập | Truy vấn có cặp / tổng | Số cặp (sketch, photo đúng) | CLS gốc thắng | Phép chiếu thắng | Tổng patch thắng |
|---|---:|---:|---:|---:|---:|
| Sketchy Ext-1 | 14.179 / 14.179 | 5.470.161 | 55,00% | 60,24% | 65,42% |
| Sketchy Ext-2 | 12.668 / 12.694 | 5.307.753 | 54,79% | 57,90% | 59,23% |
| TU-Berlin | 2.117 / 2.130 | 1.227.743 | 56,86% | 59,89% | 62,93% |

Phép thử này đo thông tin phân biệt lớp còn lại sau khi ghép cặp theo điểm text. Benchmark chấm theo lớp và phần lớn photo đúng có thể khác đối tượng cụ thể đã được vẽ. Kết quả vì thế chỉ hỗ trợ kết luận về truy hồi đúng lớp.

## Đánh giá tính mới

Tính mới ở mức thấp nếu đóng góp được mô tả là “cộng patch rồi ghép điểm text và ảnh”. TraceCLIP đã viết công thức đóng góp patch→CLS theo từng head và đọc các đóng góp trong không gian CLIP. BASIC đã nghiên cứu việc kết hợp điểm ảnh→ảnh với text→ảnh trong composed image retrieval. Việc dùng tín hiệu cục bộ cho SBIR cũng đã được nghiên cứu với mô hình học quan hệ giữa các cặp token. [TraceCLIP, công thức 1–2](https://arxiv.org/html/2607.26107v1) · [BASIC, NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/6391a02f02dc529cfa3f242fb4343c6a-Abstract-Conference.html) · [Lin và cộng sự, CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/papers/Lin_Zero-Shot_Everything_Sketch-Based_Image_Retrieval_and_in_Explainable_Style_CVPR_2023_paper.pdf)

Phát hiện thực nghiệm ở đây là tín hiệu đi từ patch vào CLS vẫn phân biệt được lớp của photo khi điểm của chính truy vấn text được giữ gần bằng nhau. Việc đo trên đầy đủ ba benchmark, so với vector ảnh gốc, phép chiếu riêng từng ảnh, các cách đọc bất đối xứng và đối chứng xáo tọa độ cho phép thu hẹp phạm vi của kết luận. Thử nghiệm chưa xác định một nguyên nhân duy nhất của khoảng cách giữa miền sketch và photo.

## Zero-shot và khả năng tái lập

Cả hai nhánh dùng cùng một OpenAI CLIP ViT-B/32 đóng băng. Từ điển text được xây từ Open Images. Mỗi sketch và mỗi photo được mã hóa độc lập. Nhãn chỉ tham gia chọn cấu hình trên seen hoặc tính metric. Lần này khóa trọng số kết hợp và cách đọc trên 32 lớp seen trước khi chấm các split chính thức. Các benchmark này từng được dùng để thăm dò trong lịch sử dự án, và β = 30 của Baseline 1 từng được chọn sau khi xem kết quả unseen. Vì vậy đây là đánh giá độc lập với việc chọn **phần kết hợp mới** trong lượt này. [Lịch sử Baseline 1](../beta30-text-baseline-v1/summary.json) · [Khóa cấu hình](lock.json)

Nhánh Git là `research/text-query-visual-fusion`. Phiên Kaggle dùng hai Tesla T4 và mã hóa 87.625 ảnh duy nhất bằng FP32. Số sketch, số photo và checksum của danh sách đường dẫn đã sắp thứ tự trùng bản Baseline 1 trên cả ba split chính thức. Sai khác lớn nhất khi tái lập mAP và precision của Baseline 1 lịch sử là 0,00094 điểm phần trăm. Kiểm tra API từ pixel trên 17 sketch và 23 photo mỗi tập cho sai lệch cosine lớn nhất dưới 0,78 × 10⁻⁶ so với mã chấm. Điểm từng truy vấn và checksum có trong gói bằng chứng. [Bảng ablation đầy đủ](ablation.csv) · [Kết quả từng truy vấn, các cặp đối chứng, log và checksum](evidence.zip)

Từ thư mục gốc của nhánh nghiên cứu trong phiên Kaggle đã gắn dữ liệu, chạy các lệnh sau.

```bash
OUT=/kaggle/working/text-query-visual-fusion/run
INPUTS=/kaggle/input/datasets/b20dccn616nguynhutun
CK=/kaggle/input/datasets/nguynminhhiuu/clipvit32/ViT-B-32.pt
python -m experiments.text_visual_fusion.run_kaggle --out "$OUT" --inputs "$INPUTS" --checkpoint "$CK" --diagnostics
python -m experiments.text_visual_fusion.directions --out "$OUT" --checkpoint "$CK"
python -m experiments.text_visual_fusion.verify --out "$OUT" --checkpoint "$CK" --archive /kaggle/working/fusion-evidence.zip
```
