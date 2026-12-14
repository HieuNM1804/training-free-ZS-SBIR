# Đọc patch cuối với một bản CLS chưa nhận thông điệp trước

Một đường truyền sớm có thể mang thông tin lớp, đồng thời định hướng lần đọc sau theo cách ít có lợi cho truy hồi. [Can thiệp hai block](../successive-patch-writes/README.md) cho thấy khi thiếu thông điệp patch ở block 11, đáp ứng của block cuối thay đổi mạnh. [Pilot](../conditional-patch-response/README.md) bác bỏ cách dùng riêng hướng chênh lệch. Tuy nhiên giữ **toàn bộ** thông điệp cuối khi vắng lần đọc trước lại tăng mAP ảnh–ảnh. Đây là phép kiểm tra tiếp theo trên mọi dòng, có báo riêng phần ngoài pilot.

## Đường truyền được thay đổi

Mỗi ảnh gốc đi qua CLIP ViT-B/32 đóng băng một lần. Ở block 11, giữ nguyên mọi token gốc cho nhánh chính. Tính thêm một bản CLS trong đó chỉ thiếu tổng có trọng số của 49 vector patch. Giữ phần tự chú ý, các bias và MLP của block 11. Các patch sau block 11 giống hệt giữa hai điều kiện vì chúng được cập nhật đồng thời từ đầu vào chung.

Ở block 12, dùng bản CLS này để tạo query và key tự chú ý. Mọi key và value của 49 patch là của luồng gốc. Với mỗi head h, cộng các value của patch theo attention mới rồi chiếu qua ma trận đầu ra, không cộng bias. Gọi tổng thông điệp là m. Lấy hướng của ((m − mean(m)) ⊙ gain) W với gain và W của LayerNorm cuối và phép chiếu thị giác. Trừ trung bình theo đúng 4.096 photo seen cố định, nhân ma trận nghịch căn hiệp phương sai có cộng trị riêng trung bình theo quy tắc cũ rồi chuẩn hóa đơn vị. So hai ảnh bằng cosine.

Chỉ thay cosine này trong [phương pháp cục bộ](../local-lexical-agreement/README.md). Các từ, truy vấn text, phản chiếu, phân bố cục bộ và hiệp phương sai đều đi theo luồng gốc. Không truyền thông điệp sửa đổi sang các đầu đọc khác. Không thêm từ, không đổi prompt, không chọn lại k hoặc β. Tất cả can thiệp chỉ dùng một ảnh và bộ mốc seen, không chia sẻ trạng thái giữa truy vấn.

## Tách query, key, tổng attention và vị trí

Đối chứng *gốc* là vector patch của cấu hình cục bộ. *Cùng phép chiếu* dùng trừ trung bình và gain như trên nhưng giữ nguyên lần đọc trước. Mọi hàng sau đó dùng cùng quy tắc chiếu. Mỗi lần thay riêng một thành phần, tất cả thành phần còn lại lấy từ đối chứng cùng phép chiếu. Tổng attention ở đây là tổng trọng số dành cho patch trong từng head. Thay vị trí là đổi phân bố có điều kiện trên 49 patch, giữ tổng cũ.

| Đường thay đổi | Ảnh–ảnh Ext-1 / Ext-2 | Kết hợp Ext-1 / Ext-2 | Top 10 ảnh mẫu khi kết hợp |
|---|---:|---:|---:|
| Gốc | 65,176 / 65,126 | 76,348 / 75,121 | 389 / 437 |
| Cùng phép chiếu | 65,117 / 65,129 | 76,329 / 75,098 | 398 / 440 |
| Chỉ key của CLS | 65,504 / 65,305 | 76,330 / 75,109 | 399 / 441 |
| Chỉ query | 67,532 / 66,333 | 76,462 / 75,182 | 415 / 446 |
| Chỉ tổng attention | 65,946 / 65,677 | 76,345 / 75,147 | 407 / 439 |
| Chỉ vị trí | 67,041 / 65,819 | 76,450 / 75,129 | 389 / 439 |
| Chặn thông điệp trước trên đường thị giác | **67,527 / 66,376** | **76,455 / 75,184** | **416 / 438** |

Hàng cuối là giả thuyết đã chọn từ pilot, giữ nguyên trên cả hai split. Các hàng khác là đối chứng. Trên 13.379 / 12.022 truy vấn ngoài pilot, nhánh ảnh–ảnh tăng 2,425 [0,278, 4,712] / 1,249 [0,034, 2,858] so với đối chứng cùng phép chiếu. Đây là các sketch khác nhưng cùng lớp và gallery, có thể cùng photo mẫu. Không xem chúng là một bộ kiểm định độc lập.

Lấy trung bình đóng góp khi thay từng thành phần trước và sau thành phần còn lại. Trên toàn bộ Sketchy, phần query của độ tăng mAP ảnh–ảnh là +2,219 [0,298, 4,253] / +1,137 [0,059, 2,589]. Phần key là +0,191 / +0,110. Nếu tách theo tổng attention và vị trí, phần tổng là +0,657 / +0,552 và phần vị trí là +1,752 / +0,694. Hai cách tách phân bổ cùng một chênh lệch, không cộng cả bốn. Các thành phần bao gồm thay đổi chuẩn hóa mốc cùng với thay đổi đầu đọc.

**Giới hạn khi kết hợp.** So với cấu hình cục bộ gốc, mức tăng còn +0,107 [−0,236, 0,438] / +0,064 [−0,144, 0,307]. Trên Ext-1, 26 lượt trượt được cứu nhưng 52 lượt trúng chuyển thành trượt, tổng từ 1.151 lên 1.177. Trên Ext-2, 23 lượt được cứu và 20 lượt trúng bị mất, tổng từ 726 xuống 723. Điểm ảnh–ảnh tăng rõ hơn điểm kết hợp. Không có đủ bằng chứng rằng phép thay đổi này cải thiện đồng đều cấu hình đầy đủ.

[Mã tính](../../../tf_sbir/early_write_ablation.py) · [Chấm toàn bộ](../../../experiments/early_write_ablation/study.py) · [Ext-1](results/full-sketchy_1.json) · [Ext-2](results/full-sketchy_2.json)

## Cấu hình khóa và chạy lại từ pixel

Cấu hình chọn trước cần vượt cả hai đối chứng ở cả hai split khi kết hợp, hơn 75 mAP mỗi split và không giảm trung bình đều tỷ lệ tìm ảnh mẫu trong top 10. Điều kiện chuyển giao này không bảo đảm ý nghĩa thống kê. [Bản khóa](results/transfer-lock.json) ghi SHA-256 của báo cáo, nguồn và cấu hình 601/10 cho prior, 601/30 cho vector text. Mã chạy `bec67c8`. Chỉ hàng đã định trước và đối chứng gốc được chấm trên TU. TU đã xuất hiện ở các nghiên cứu trước nên đây là lần đo chuyển bộ lặp lại. Không chọn lại cấu hình dựa trên kết quả TU.

| Cấu hình dùng chung | Ext-1 mAP@all / P@100 | Ext-2 mAP@200 / P@200 | TU mAP@all / P@100 | Trung bình mAP |
|---|---:|---:|---:|---:|
| B1 lịch sử, k = 8 | 66,652 / 71,013 | 68,443 / 66,782 | 68,066 / 72,800 | 67,720 |
| B1 mạnh, k = 601 | 68,460 / 73,863 | 69,887 / 67,546 | 69,852 / 75,107 | 69,400 |
| B1 mạnh × trùng từ CLS | 74,322 / 75,765 | 71,549 / 70,301 | 74,154 / 75,378 | 73,342 |
| Cục bộ, chạy lại từ pixel | 76,348 / 80,119 | 75,120 / 73,295 | 74,688 / 78,508 | 75,386 |
| Cục bộ với đường thị giác mới | **76,455 / 80,137** | **75,184 / 73,393** | **75,218 / 78,886** | **75,619** |

Đối chứng mạnh B1 k = 601, β = 30 là cấu hình được chọn trước theo [kết quả B1 trên hai split Sketchy](../baseline1-image-image-75/tuning.csv). Cùng checkpoint, gallery và bộ chấm. B1 không nhận mốc photo seen. Cấu hình đầy đủ thêm 4.096 mốc seen không nhãn. Cả hai bên dùng từ điển 601 từ Open Images với một prompt drawing và một prompt photo. Trung bình trên ba giao thức chỉ là số mô tả do ngưỡng AP khác nhau.

| Mức tăng mAP và khoảng 95% theo lớp | Ext-1 | Ext-2 | TU |
|---|---:|---:|---:|
| So với B1 mạnh | +7,994 [5,651, 10,403] | +5,297 [1,754, 8,564] | +5,366 [2,762, 8,307] |
| So với B1 mạnh × trùng từ CLS | +2,133 [−0,020, 4,670] | +3,636 [0,201, 7,466] | +1,064 [−1,205, 3,393] |
| So với phương pháp cục bộ chạy lại | +0,107 [−0,236, 0,438] | +0,064 [−0,144, 0,307] | +0,530 [0,148, 0,943] |

Cấu hình đầy đủ tốt hơn B1 mạnh ở 24/25, 18/21 và 22/30 lớp. Riêng thay đổi đường thị giác tăng trung bình 0,233 điểm, thấp hơn nhiều mức tăng 6,219 điểm của toàn cấu hình. Trên TU, nó tăng mAP ở 22/30 lớp và cứu 3 truy vấn nhưng làm hỏng 8 truy vấn khác. Số lần trượt mới là 111/2.130 so với 106 ở đối chứng cục bộ và 88 ở B1 mạnh. [Bảng đầy đủ theo phương pháp](comparison.csv) ghi cả số cứu và mất khi so riêng với từng đối chứng.

Đối chứng chạy lại bằng API độc lập từ pixel. Chênh lệch mAP tuyệt đối với đối chứng đã công bố trước dưới 0,0005 điểm trên mỗi bộ. Sai số float32 theo cặp có thể đổi thứ tự ở ngưỡng. Trên Sketchy, chênh lệch AP lớn nhất của từng truy vấn giữa hai cách chạy của phương pháp mới là 0,000092 / 0,001908 trên thang 0–1, chênh lệch precision lớn nhất 0,010 / 0,005. Không có biến đổi trạng thái trúng mẫu top 10. Chương trình thử riêng lẻ và lặp trong batch một số ảnh đầu, sai lệch descriptor tối đa 0,000031. Bộ chấm trực tiếp theo từng truy vấn được dùng trên toàn bộ lần chạy lại. Bảng ablation dùng bộ chấm theo batch đã đối chiếu với bộ chấm trực tiếp ở mỗi 4.096 dòng. Đối chứng gốc theo batch 64 khớp bảng công bố trước trong 0,0000003 AP, precision trùng toàn bộ. Phép chấm cấu trúc cũ dùng batch 128 có một số thứ hạng khác, được kiểm tra riêng trong mã.

[Chạy lại Ext-1](results/replay-sketchy_1.json) · [Ext-2](results/replay-sketchy_2.json) · [TU](results/replay-tuberlin.json) · [Đối chiếu các cấu hình](../../../experiments/early_write_ablation/comparison.py)

## Từ điển chứa bao nhiêu tên lớp đánh giá?

Sau khi khóa và chạy xong, đối chiếu tên lớp với từ điển 601 từ bằng cách chuyển chữ thường và thay dấu gạch dưới bằng khoảng trắng. Không loại bỏ từ hoặc tính lại điểm. Mọi sketch trong một nhóm được giữ nguyên gallery ban đầu. [Từng lớp, gồm cả số truy vấn trượt](vocabulary.csv)

| Nhóm tên lớp | Số lớp | Số sketch | B1 mạnh | Điểm đã khóa | Mức tăng |
|---|---:|---:|---:|---:|---:|
| Ext-1 trùng tên | 18 | 10.214 | 73,646 | 81,565 | +7,918 |
| Ext-1 khác tên | 7 | 3.965 | 55,101 | 63,292 | +8,191 |
| Ext-2 trùng tên | 14 | 8.460 | 73,979 | 78,855 | +4,875 |
| Ext-2 khác tên | 7 | 4.234 | 61,710 | 67,851 | +6,141 |
| TU trùng tên | 15 | 1.070 | 68,888 | 74,714 | +5,825 |
| TU khác tên | 15 | 1.060 | 70,824 | 75,728 | +4,903 |

Nhóm khác tên có thể có từ đồng nghĩa, từ rộng hơn hoặc từ cụ thể hơn. Ví dụ lớp *airplane* có thể hưởng lợi từ *aircraft*. Đây là kiểm tra sự phụ thuộc vào cách viết trên những lớp khác nhau, không chứng minh khả năng hoạt động khi từ điển thiếu khái niệm. So sánh nhóm có điều kiện theo lớp, không phải tác động nhân quả của việc có hay thiếu một từ. Chỉ dùng danh sách lớp để phân tầng sau chấm.

## Sử dụng

[API](../../../tf_sbir/withheld_visual_retrieval.py) dùng cùng checkpoint OpenAI ViT-B/32 và tệp mốc đã khóa như phương pháp cục bộ. Cần cung cấp các ảnh seen gốc một lần để tính thống kê cho đầu đọc thay đổi. Mỗi batch tham chiếu là một cặp gồm danh sách mã dòng theo đúng thứ tự của anchors.pt và tensor pixel CLIP đã chuẩn hóa. [Ví dụ nạp mốc, kiểm tra độ độc lập và chấm](../../../experiments/early_write_ablation/replay.py).

```python
from tf_sbir.withheld_visual_retrieval import WithheldVisualRetrieval

model = WithheldVisualRetrieval(checkpoint, anchors, reference_batches)
q = model.encode([sketch_pil], "sketch")
g = model.encode(photos_pil, "photo")
scores = model.scores(q, g)
```

Bản chạy dùng hai Tesla T4 Kaggle, seed 42, không gradient, không huấn luyện, không augmentation, không thống kê trên gallery. Cả 14.179 / 12.694 / 2.130 sketch và 17.100 / 12.552 / 27.262 photo đều được chấm, gồm 12 / 47 / 400 dòng trùng byte sau dòng đầu. Một mốc seen trùng byte với một ảnh đánh giá và được giữ nguyên. Khoảng 95% lấy mẫu lại theo lớp 5.000 lần, không hiệu chỉnh nhiều phép thử. Hai split Sketchy có bốn lớp chung.

[ResCLIP](https://openaccess.thecvf.com/content/CVPR2025/papers/Yang_ResCLIP_Residual_Attention_for_Training-free_Dense_Vision-language_Inference_CVPR_2025_paper.pdf) và [SCLIP](https://arxiv.org/abs/2312.01597) đã sửa attention của CLIP cho dự đoán dày. [Hydra Effect](https://arxiv.org/abs/2307.15771) là tiền lệ cho hiện tượng bù sau can thiệp. Phần nghiên cứu riêng ở đây là giữ nguyên mọi patch, chặn một lần truyền tới CLS chỉ để đọc lại thông điệp sau, tách phần do query và key, kiểm tra ảnh hưởng ở mức truy vấn và so hai miền. Không có căn cứ quy toàn bộ mức tăng so với B1 cho cơ chế này. Chưa có tập kiểm định độc lập cuối cùng.

```powershell
python -m experiments.early_write_ablation.verify
python -m experiments.early_write_ablation.comparison
python -m experiments.early_write_ablation.vocabulary
python -m pytest tests/test_early_write_ablation.py -q
```
