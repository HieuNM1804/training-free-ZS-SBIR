# Đọc 49 patch cuối bằng các bộ lọc cố định của CLIP

**Kết quả chính.** B1 kết hợp với đầu đọc mới đạt 76,964 / 75,498 / 75,216 mAP trên toàn bộ Sketchy Ext-1, Ext-2 và TU-Berlin. Mỗi ảnh chỉ cần một lần chạy CLIP ViT-B/32 đóng băng. Mọi phép biến đổi của ảnh đầu vào đều dùng riêng ảnh đó, các tham số của checkpoint và các tài nguyên cố định đã phê duyệt.

## Bằng chứng dẫn đến cách đọc này

Trong [can thiệp trước](../early-write-ablation/README.md), bỏ một lần trao đổi từ patch vào CLS có thể giúp lần đọc sau. Nhưng [lấy CLS trước block 11](../last-query-specificity/README.md) cũng cho kết quả tốt. Khi giữ các patch cuối và [thay riêng query bằng trạng thái CLS tại 23 vị trí](../query-depth-timing/README.md), mức giảm tập trung ở các MLP cuối trước khi đọc. Ngay cả CLS ban đầu, giống nhau giữa mọi ảnh, cũng có thể làm tốt hơn CLS sau 11 block trên pilot.

[Phân rã thành phần](../initial-query-controls/README.md) cho thấy cả bias và hướng của CLS ban đầu đều có ích. Chuyển cùng tập trọng số sang các vị trí khác làm giảm trên 45 điểm mAP ảnh–ảnh ở cả hai pilot. Đặt lại tổng trọng số 49 patch bằng nhau giữa các head vẫn duy trì kết quả tốt. Điều này dẫn tới phép đọc tách rời khỏi CLS cuối ở cả hai đường, query và cạnh tự chú ý. Chọn đúng mốc trước lần tương tác ảnh đầu tiên vì ở đó query là hằng số. Không lấy layer có điểm cao nhất.

## Từ checkpoint tới 12 bộ lọc

Gọi c₀ là CLS cộng vị trí của nó và qua ln_pre. Mỗi head h có 64 chiều. Cho L là LayerNorm đầu block 12 và zᵢ = L(pᵢ), pᵢ là **patch gốc sau block 11**. Theo quy ước vector cột, tính trước cho mỗi head

```text
qₕ = W_Q,h L(c₀) + b_Q,h
fₕ = W_K,hᵀ qₕ / √64
aₕᵢ = softmax trên 49 vị trí của fₕᵀ zᵢ
m = W_O concatₕ(Σᵢ aₕᵢ W_V,h zᵢ)
```

Bias của key đóng góp cùng một hằng số ở mọi vị trí và triệt tiêu qua softmax. Phép đọc chỉ lấy thông điệp patch nên bỏ bias ở value và đầu ra. Có thể tính trước 12 vector fₕ, mỗi vector 768 chiều. Các vector này giống nhau cho sketch và photo. Trọng số aₕᵢ vẫn khác nhau theo ảnh vì phụ thuộc zᵢ. Khi đọc m không cần CLS sau block 11, không xoay embedding cuối về một mục tiêu, không tạo thêm góc nhìn. Các patch vẫn mang thông tin trao đổi với CLS trong 11 block trước.

Trừ trung bình theo 768 tọa độ của m, nhân gain của ln_post, chiếu sang 512 chiều rồi chuẩn hóa đơn vị. Tính tâm và nghịch căn hiệp phương sai có điều chuẩn theo [quy tắc cũ](../../../tf_sbir/single_noun.py) trên 4.096 photo seen không nhãn, mỗi mốc cũng dùng cách đọc này. Trừ tâm, nhân ma trận và chuẩn hóa đơn vị để so bằng cosine V.

**Phần giữ nguyên.** [Nhánh từ cục bộ](../local-lexical-agreement/README.md) tiếp tục dùng [phản chiếu trong MLP cuối](../layernorm-fiber/README.md) và các patch từ luồng gốc. Gọi W là tích vô hướng của hai phân bố từ, T là cosine giữa điểm truy vấn qua text và photo theo hình học đối ngẫu, D là phân kỳ KL giữa các phân bố Gaussian có trung bình bằng 0 của hai ảnh. Điểm đầy đủ là W × ((T + V)/2) × exp(−D). Chỉ V thay đổi. B1 mạnh dùng k = 601, β = 30, được chọn trước theo [bảng thăm dò cũ](../baseline1-image-image-75/tuning.csv). Nhánh kết hợp giữ k = 601, β = 10 cho prior, β = 30 cho vector text. Mỗi miền có một prompt trên 601 danh từ Open Images. Không dò tham số hoặc trọng số mới.

## Bốn điều kiện giữ cùng phép chiếu

| Query và miền softmax | Ảnh–ảnh Ext-1 / Ext-2 | Kết hợp Ext-1 / Ext-2 | Trúng ảnh mẫu top 10 khi kết hợp |
|---|---:|---:|---:|
| CLS cuối, 50 token | 65,117 / 65,129 | 76,329 / 75,098 | 398 / 440 |
| CLS cuối, 49 patch | 66,332 / 65,542 | 76,484 / 75,219 | 397 / 446 |
| CLS đầu vào, 50 token | 68,815 / 67,253 | 76,826 / 75,374 | 419 / 474 |
| CLS đầu vào, 49 patch | **69,389 / 68,045** | **76,964 / 75,498** | 417 / 494 |

50 token gồm key CLS gốc. Ở cả bốn điều kiện chỉ cộng value của 49 patch. Lấy trung bình đóng góp khi thay query trước và sau khi bỏ key CLS. Đối với mAP ảnh–ảnh, thay query đóng góp +3,378 / +2,313, bỏ key CLS đóng góp +0,894 / +0,602. Sau kết hợp, hai mức này còn +0,489 / +0,278 và +0,147 / +0,123. Các con số bao gồm việc tính lại chuẩn hóa mốc theo từng đầu đọc.

Trên 13.379 / 12.022 sketch ngoài pilot, mAP ảnh–ảnh hơn bản [chặn thông điệp](../early-write-ablation/README.md) 1,861 [0,542, 3,163] / 1,683 [−0,084, 3,768] điểm. Các sketch này vẫn cùng lớp và gallery với pilot và có thể cùng ảnh mẫu. Kết quả hai split cùng vượt tiêu chí đã ghi trước. Chỉ cấu hình cuối được chuyển, sau khi [khóa mã và báo cáo](results/transfer-lock.json) với SHA-256 `0b47de2992319daf46fe26832e01baf1271f91346fa8418d39b66afd796aeea5`.

[Toàn bộ Ext-1](results/full-sketchy_1.json) · [Ext-2](results/full-sketchy_2.json) · [Thiết kế thử nghiệm](../../../experiments/static_patch_read/study.py) · [Phép chiếu và đối chứng](../../../tf_sbir/static_patch_read.py)

## Chạy lại từ pixel và chấm từng truy vấn

| Phương pháp | Ext-1 mAP@all / P@100 | Ext-2 mAP@200 / P@200 | TU mAP@all / P@100 | Trung bình mAP |
|---|---:|---:|---:|---:|
| B1 lịch sử, k = 8 | 66,652 / 71,013 | 68,443 / 66,782 | 68,066 / 72,800 | 67,720 |
| B1 mạnh, k = 601 | 68,460 / 73,863 | 69,887 / 67,546 | 69,852 / 75,107 | 69,400 |
| B1 mạnh × trùng từ CLS | 74,322 / 75,765 | 71,549 / 70,301 | 74,154 / 75,378 | 73,342 |
| Phương pháp cục bộ | 76,348 / 80,119 | 75,120 / 73,295 | 74,688 / 78,508 | 75,386 |
| Chặn lần đọc trước | 76,455 / 80,137 | 75,184 / 73,393 | 75,218 / 78,886 | 75,619 |
| Bộ lọc cố định, 49 patch | **76,964 / 80,512** | **75,498 / 73,694** | 75,216 / 78,892 | **75,893** |

![Chênh lệch có ghép cặp với bốn đối chứng](contrasts.png)

| Mức tăng mAP so với từng đối chứng | Ext-1 | Ext-2 | TU |
|---|---:|---:|---:|
| B1 mạnh | +8,504 [5,997, 11,156] | +5,612 [2,149, 8,915] | +5,364 [2,816, 8,309] |
| B1 mạnh × trùng từ CLS | +2,642 [0,342, 5,455] | +3,950 [0,560, 7,942] | +1,062 [−1,080, 3,313] |
| Phương pháp cục bộ | +0,616 [0,135, 1,131] | +0,378 [−0,073, 0,920] | +0,528 [0,089, 1,002] |
| Chặn lần đọc trước | +0,509 [0,168, 0,922] | +0,314 [−0,006, 0,699] | −0,002 [−0,402, 0,381] |

Cấu hình mới hơn B1 mạnh ở 24/25, 18/21, 23/30 lớp. Mức tăng 6,493 điểm là của toàn cấu hình. Riêng đổi đầu đọc tăng trung bình 0,507 điểm so với phương pháp cục bộ hoặc 0,274 điểm so với chặn lần đọc trước. Hai cách đọc sau cùng gần như hòa trên TU. Không chọn cách đọc riêng theo từng bộ.

**Lỗi hoàn toàn.** So với B1 mạnh, phương pháp mới cứu 326 / 293 / 31 truy vấn trượt, nhưng làm mất 417 / 312 / 57 lượt trúng. Số trượt tăng từ 1.075 / 691 / 88 lên 1.166 / 710 / 114. Trượt nghĩa là không có ảnh đúng lớp trong top 100 ở Ext-1 và TU, hoặc top 200 ở Ext-2. [Bảng ghép cặp đầy đủ](comparison.csv)

**Phụ thuộc từ điển.** Khi đối chiếu cách viết tên lớp sau chấm, nhóm khác tên gồm 7 / 7 / 15 lớp. Ở nhóm này mAP tăng từ 55,101 / 61,710 / 70,824 lên 64,335 / 68,623 / 75,302. Có thể còn từ đồng nghĩa. Không dùng tên lớp để sửa từ điển. [Từng lớp](vocabulary.csv)

**Phạm vi.** ViT-B/32 đóng băng, hai T4 Kaggle, seed 42. Đủ 14.179 / 12.694 / 2.130 sketch và 17.100 / 12.552 / 27.262 photo, giữ cả 12 / 47 / 400 dòng trùng byte sau lần đầu. Một mốc seen trùng byte với một ảnh đánh giá, giữ nguyên. Không huấn luyện, không gradient, không augmentation, không thống kê trên gallery hoặc trên sketch khác để truy hồi. Nhãn và ID ảnh mẫu chỉ dùng để đánh giá, chọn pilot và phân tích. Hai split Sketchy có bốn lớp chung. TU đã xuất hiện ở các đợt trước, chỉ đo chuyển bộ lặp lại. Trung bình ba giao thức là số mô tả. Khoảng 95% lấy mẫu lại 5.000 lần theo lớp, chưa hiệu chỉnh nhiều phép thử và quá trình phát triển phương pháp. Chưa có kiểm định độc lập cuối cùng.

**Kiểm tra sai số.** Bộ lọc gộp từ Q và K khớp phép tính trực tiếp với sai lệch descriptor tối đa 0,00000024. API nhận từng ảnh và batch lặp, sai lệch dưới 0,000031. Hai lần chấm Sketchy lệch dưới 0,00005 điểm mAP. Sai lệch AP lớn nhất cho một truy vấn là 0,000055 / 0,006988 trên thang 0–1, precision tối đa lệch một ảnh ở ngưỡng, không có lượt trúng ảnh mẫu top 10 bị đảo. Bảng chính dùng bộ chấm gốc theo từng truy vấn.

[Chạy lại Ext-1](results/replay-sketchy_1.json) · [Ext-2](results/replay-sketchy_2.json) · [TU](results/replay-tuberlin.json) · [Khóa và chấm](../../../experiments/static_patch_read/replay.py)

## Đóng góp và giới hạn

[TraceCLIP](https://arxiv.org/html/2607.26107v1) đã tách thông điệp patch vào CLS cho bài toán định vị. [CaiT](https://arxiv.org/pdf/2103.17239) kiểm tra việc đặt CLS muộn và bỏ key CLS. [Scaling Vision Transformers](https://arxiv.org/pdf/2106.04560) đã so sánh nhiều cách gom patch. Vì vậy đóng góp có thể bảo vệ là phép can thiệp lên một CLIP có sẵn, giữ nguyên mọi patch cuối, xác định thời điểm CLS gây bất lợi và kiểm tra hiệu ứng ở cả hai miền. [Thay chéo bản đồ chung và riêng của từng head](../head-map-sharing/README.md) cho thấy phần lớn mức tăng ảnh–ảnh sau chuẩn hóa theo mốc gắn với phần chung. Chưa thể khẳng định đây là phương pháp đầu tiên dùng một query cố định hay cải thiện đáng kể so với mọi đối chứng.

### Tiền lệ trực tiếp và kiểm tra thiên lệch vị trí

Mục 5.2 của [Is CLIP Cross-Eyed?](https://arxiv.org/html/2604.05971v1) đã đặt trọng số CLS tự chú ý ở block cuối về 0 rồi chuẩn hóa lại trọng số patch. Về mặt đại số đây chính là softmax trên 49 patch dùng ở hai hàng trong bảng bốn điều kiện. Không tính bước này là phát minh mới. Khi giữ phép chuẩn hóa đó, thay riêng query làm mAP ảnh–ảnh tăng 3,057 / 2,503 điểm và mAP đầy đủ tăng 0,480 / 0,279 điểm trên toàn bộ Sketchy. [Đối chứng vị trí](../spatial-prior-test/README.md) cho thấy một phần đáng kể mức tăng trên pilot có thể được tái hiện bằng ưu tiên gần tâm chung cho mọi ảnh. Cách giải thích đơn thuần bằng khớp hình dạng riêng từng vật thể chưa đủ.

## Sử dụng

[API](../../../tf_sbir/static_patch_retrieval.py) dùng tệp anchors.pt gốc và các batch mốc theo đúng thứ tự ID để tính thống kê một lần. Mỗi batch mốc là cặp gồm danh sách ID và tensor ảnh đã chuẩn hóa. Không đưa pixel ảnh kiểm định vào bước tạo mốc. Ví dụ chuẩn bị đầu vào có trong hàm fixed_bank của mã chấm.

```python
from tf_sbir.static_patch_retrieval import StaticPatchRetrieval

model = StaticPatchRetrieval(checkpoint, anchors, reference_batches)
q = model.encode([sketch_pil], "sketch")
g = model.encode(photos_pil, "photo")
scores = model.scores(q, g)
```

```powershell
python -m experiments.static_patch_read.verify
python -m experiments.static_patch_read.comparison
python -m experiments.static_patch_read.vocabulary
python -m experiments.static_patch_read.figure
python -m pytest tests/test_static_patch_read.py -q
```
