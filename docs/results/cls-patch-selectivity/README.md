# Tín hiệu từ patch tới CLS trong truy hồi sketch → photo

Trên Sketchy Ext-1, Baseline 2 trả về ảnh thuộc lớp *scissors* cho **8.116 trong 8.981 truy vấn sai top-1**. Hai truy vấn dưới đây vẽ một ngọn núi lửa và một máy bay, nhưng đều tìm thấy ảnh kéo có đường viền mảnh trên nền tối. Một can thiệp chỉ ở lần CLS đọc 49 patch trong block 12 của CLIP ViT-B/32 giảm số lỗi top-1 rơi vào lớp kéo xuống **1.697** và tăng mAP@all từ **30,29% lên 60,24%**. Trên 6.063 truy vấn còn lại sau khi loại nhóm lỗi kéo ban đầu khỏi phép phân tích, mAP vẫn tăng 27,81 điểm phần trăm.

## Kết quả trên toàn bộ gallery

Mỗi sketch và photo chỉ dùng một ảnh RGB gốc. Cả hai đi qua cùng một encoder đóng băng và cho ra một vector đơn vị 512 chiều. Bảng dùng điểm cosine và evaluator KD-SBIR của repository. Khoảng 95% lấy bootstrap ghép cặp theo lớp 5.000 lần, giữ trọng số theo số sketch như khi tính mAP.

| Tập unseen | Sketch / photo | Metric | Baseline 2 | Phương pháp đã khóa | Δ mAP, điểm phần trăm [95%] |
|---|---:|---|---:|---:|---:|
| Sketchy Ext-1, 25 lớp | 14.179 / 17.100 | mAP@all / P@100 | 30,29 / 41,62 | **60,24 / 72,01** | +29,95 [25,81, 33,99] |
| Sketchy Ext-2, 21 lớp | 12.694 / 12.552 | mAP@200 / P@200 | 36,33 / 33,83 | **61,77 / 58,24** | +25,44 [19,72, 31,07] |
| TU-Berlin Ext, 30 lớp | 2.130 / 27.262 | mAP@all / P@100 | 29,08 / 46,28 | **57,63 / 70,33** | +28,55 [23,75, 33,46] |

Mức tăng mAP trung bình trong lớp có dấu dương ở 25/25, 21/21 và 30/30 lớp tương ứng. Hai split Sketchy dùng chung bốn lớp. TU-Berlin là kiểm tra chuyển sang bộ dữ liệu khác trong cùng hướng sketch → photo.

## Cách tạo embedding

Gọi **u** là embedding CLIP gốc đã chuẩn hóa. Trong mỗi head ở block 12, đầu ra attention cho CLS trước khi nối các head là

$$
a_0 v_0 + \sum_{i=1}^{49} a_i v_i .
$$

Chỉ số 0 là CLS. Để tạo một tham chiếu cho **chính ảnh đang xét**, giữ $a_0v_0$ và đặt tổng thông điệp từ 49 patch bằng 0. Hệ số $a_0$ vẫn lấy từ softmax đã nhìn thấy đủ 50 key. Sau đó chạy output projection của attention, cộng residual, chạy MLP, LayerNorm và visual projection gốc để thu vector đơn vị **r**. Phần CLS đi vào block đã mang thông tin của ảnh qua 11 block trước. Vì vậy **r** có thể chứa cả thông tin về vật thể.

Embedding dùng để truy hồi là

$$
e(x)=\frac{u-(u^\top r)r}{\lVert u-(u^\top r)r\rVert_2},\qquad s(q,g)=e(q)^\top e(g).
$$

Nếu độ dài phần dư dưới độ phân giải số FP16, mã trả về **u**. Hai phép đọc dùng chung 11 block đầu. Phương pháp đọc từng ảnh độc lập, không cần tên lớp, văn bản, ảnh khác, gradient hay thống kê gallery. Đây là phép chiếu lên siêu phẳng riêng của từng ảnh. Một phép quay trực giao chung cho mọi embedding sẽ bảo toàn cosine. I-JEPA học một predictor để dự đoán embedding vùng đích từ ngữ cảnh nhìn thấy. [Mã suy luận](../../../tf_sbir/patch_delivery.py) · [I-JEPA, hình 3](https://openaccess.thecvf.com/content/CVPR2023/papers/Assran_Self-Supervised_Learning_From_Images_With_a_Joint-Embedding_Predictive_Architecture_CVPR_2023_paper.pdf)

## Điều gì ở block cuối ảnh hưởng đến thứ hạng?

Giả thuyết ban đầu cho rằng tín hiệu hữu ích chủ yếu đến từ **vị trí patch được CLS ưu tiên**. Phép thử thay các trọng số patch trong từng head bằng trung bình của chúng, giữ nguyên tổng attention vào patch, trọng số CLS và toàn bộ value. Phần chênh trước output projection lúc này chính xác bằng $\sum_i (a_i-\bar a)v_i$. Chiếu bỏ hướng của đầu ra tham chiếu này tạo cách đọc *ưu tiên vị trí* trong bảng dưới. Phương pháp đã khóa dùng tham chiếu triệt **toàn bộ** thông điệp value từ patch ở đúng block đó.

| Phép đọc, mAP (%) | Ext-1 | Ext-2 | TU-Berlin |
|---|---:|---:|---:|
| Baseline 2 | 30,29 | 36,33 | 29,08 |
| Dùng trực tiếp đầu ra khi attention vào patch phân bố đều | 15,80 | 19,06 | 17,05 |
| Giữ phần gắn với ưu tiên vị trí | 44,45 | 54,49 | 31,25 |
| **Phương pháp đã khóa, áp dụng cả hai phía** | **60,24** | **61,77** | **57,63** |
| Cùng góc với phương pháp đã khóa, tham chiếu từ canvas trắng | 47,59 | 56,64 | 39,67 |
| Cùng góc với phương pháp đã khóa, tham chiếu hoán vị attention giữa các patch | 47,30 | 56,48 | 37,39 |
| Chỉ áp dụng phương pháp đã khóa cho sketch | 61,69 | 65,40 | 62,18 |
| Chỉ áp dụng cho photo | 41,20 | 50,61 | 37,87 |

So với đối chứng hoán vị **cùng góc trên từng ảnh**, phương pháp đã khóa hơn 12,93 [9,70, 16,29], 5,28 [1,39, 8,74] và 20,24 [16,75, 24,01] điểm mAP. Đối chứng canvas trắng cũng cải thiện so với Baseline 2. Vì vậy một phần mức tăng có thể thu được bằng việc loại một hướng chung. Phần tăng thêm phụ thuộc vào hướng tham chiếu do ảnh và đường truyền patch tạo ra.

Đường truyền này có tác động bất đối xứng. Cosine trung bình giữa đầu ra gốc và tham chiếu triệt patch trên Ext-1 là 0,928 ở sketch và 0,888 ở photo. Hai split còn lại cũng có thứ tự này. Chỉ can thiệp phía sketch cao hơn cấu hình hai phía lần lượt 1,45, 3,63 và 4,55 điểm mAP. Khoảng 95% cho ba chênh lệch là [−1,85, 5,18], [0,50, 7,44] và [1,19, 7,90]. Đây là ablation theo miền. Kết quả chính dùng cấu hình hai phía đã chọn trên seen.

### Khoảng cách miền và khả năng phân biệt lớp

Tính các đại lượng sau **sau khi** đã tạo embedding và chấm thứ hạng. Mỗi lớp có trọng số bằng nhau. Biên xuyên miền là cosine trung bình cho cặp cùng lớp trừ cosine trung bình cho cặp khác lớp. Tỷ lệ là biên xuyên miền chia trung bình hai biên nội miền, với cặp nội miền loại chính mẫu đang xét.

| Tập | Biên xuyên miền, gốc → mới | Tỷ lệ xuyên miền / nội miền, gốc → mới | Khoảng cách giữa tâm hai miền, gốc → mới |
|---|---:|---:|---:|
| Ext-1 | 0,085 → 0,228 | 0,589 → 0,660 | 0,491 → 0,389 |
| Ext-2 | 0,077 → 0,195 | 0,554 → 0,583 | 0,488 → 0,412 |
| TU-Berlin | 0,092 → 0,229 | 0,601 → 0,632 | 0,606 → 0,407 |

Trên Ext-1, phép hoán vị cùng góc đưa hai tâm miền đến khoảng cách **0,382**, còn gần hơn cấu hình đã khóa. Tuy vậy, biên cùng lớp của đối chứng này chỉ đạt **0,161** và mAP đạt **47,30%**. Thu hẹp khoảng cách trung bình giữa hai miền chưa đủ để giải thích vì sao các ảnh đúng lớp lên hạng.

### Các lỗi được sửa và các lỗi phát sinh

Trên Ext-1, số ảnh gallery khác nhau từng được trả về ở hạng 1 tăng từ **276 lên 1.618**. Nếu giữ cố định photo đúng và photo sai có điểm Baseline 2 cao nhất cho từng sketch, can thiệp đảo đúng 5.536/8.981 cặp đang sai và đảo sai 53/5.198 cặp đang đúng. Khi cho **toàn gallery** cạnh tranh lại, có **4.976** truy vấn đổi từ sai sang đúng và **84** đổi từ đúng sang sai. Hình lấy hai ví dụ đầu của mỗi chiều thay đổi theo SHA-256 của đường dẫn với seed 42. Hai dòng cuối minh họa các trường hợp nhầm cốc với chai và sóc với ốc sên.

![Bốn sketch với ảnh hạng nhất trước và sau can thiệp, gồm hai lỗi được sửa và hai lỗi phát sinh.](top1-examples.jpg)

Trên TU-Berlin có 128 truy vấn hòa giữa photo đúng và sai tốt nhất của baseline. Kiểm tra bảy cặp tệp gallery liên quan cho thấy hai ảnh trong từng cặp có pixel đầu vào giống hệt nhau sau tiền xử lý dù mang nhãn khác nhau. Benchmark được chấm đủ gallery với quy tắc xử lý hòa gốc. Các đếm đảo cặp dùng bất đẳng thức nghiêm.

## Quan hệ với prior art và giới hạn kết luận

- **Decomposition của CLIP.** Gandelsman và cộng sự phân rã attention thành các đóng góp theo head và vị trí. Khi thay trực tiếp đóng góp self-attention của CLS bằng trung bình tập ảnh, accuracy ImageNet của ViT-B/16 đi từ 70,22 xuống 69,37. Công trình này cung cấp phép phân rã dùng ở đây. Đóng góp thực nghiệm của lượt SBIR là so sánh hai tham chiếu trên từng ảnh sau đuôi phi tuyến, rồi đo cả thứ hạng xuyên miền, đối chứng cùng góc và tác động riêng ở sketch. [Gandelsman và cộng sự, §3.3 và phụ lục A.2](https://arxiv.org/html/2310.05916v4)
- **Segmentation và localization.** MaskCLIP đọc các value của lớp attention cuối để gán nhãn theo vị trí. ClearCLIP cho thấy với q–q attention trên B/16, bỏ residual làm mIoU trung bình tăng từ 27,3 lên 33,7, rồi bỏ FFN nâng lên 37,5. Các phép thử đó tối ưu khả năng phân biệt patch. Thí nghiệm hiện tại giữ residual và MLP trong cả hai phép đọc CLS, rồi kiểm tra xem ảnh của đúng lớp có lên hạng hay không. [MaskCLIP, §3.3](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136880687.pdf) · [ClearCLIP, bảng 1](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/06346.pdf)
- **Hình học của phép chiếu.** IsoCLIP phân rã tích của hai projector thị giác và văn bản. Trên các benchmark trong bảng 4, whitening riêng projector ảnh tăng điểm trung bình B/16 từ 46,3 lên 49,0, còn giữ dải phổ giữa của toán tử liên phương thức đạt 52,8. Kết quả đó cho thấy có thể cải thiện retrieval ngay tại đầu đọc. Ở đây projector thị giác giữ nguyên và hướng bị loại thay đổi theo ảnh. [IsoCLIP, §3 và bảng 4](https://arxiv.org/html/2603.19862v1)
- **Truy hồi xuyên miền.** CLAIR dùng cặp prompt miền để tính phép căn trực giao. Ablation của họ đưa P@50 trung bình trên DomainNet từ 42,44 lên 48,93 khi áp phép căn vào vanilla CLIP. Đó là tiền lệ cụ thể cho việc căn miền. Ở đây tham chiếu đến từ lần truyền value bên trong chính ảnh. [CLAIR, §4.4 và bảng 3](https://arxiv.org/html/2508.12290v1)
- **Hình dạng, texture và ý nghĩa của nhãn.** Thí nghiệm cue-conflict của Gavrikov và cộng sự đo riêng shape bias và accuracy khi hình dạng và texture xung đột. Herzog và Wang cho thấy trong retrieval, phép chiếu thiên về vật thể chính có thể giúp nhãn đối tượng nhưng làm giảm mAP khi nhãn là thời tiết hoặc thời điểm trong ngày. Các ví dụ kéo mô tả một kiểu lỗi quan sát được. Việc tách ảnh hưởng nhân quả của nền, nét vẽ và texture cần một đối chứng thay đổi riêng từng thuộc tính. [Gavrikov và cộng sự, bảng 1](https://proceedings.iclr.cc/paper_files/paper/2025/file/9a6594daf38b3c1dea5a63e47ac41ed3-Paper-Conference.pdf) · [Herzog và Wang, §4.4](https://arxiv.org/html/2603.16100v1)

Bằng chứng xác định một can thiệp đủ để cải thiện cosine retrieval theo lớp ở block 12. Nó cũng cho thấy việc ưu tiên vị trí chỉ giải thích một phần hiệu quả. Một checkpoint đóng băng chưa cho phép quy riêng hiện tượng cho loss tiền huấn luyện image–text, xác định tầng đầu tiên sinh ra thiên lệch, hay suy rộng sang truy hồi đúng cá thể.

## Độ mới của phương pháp và đối chứng bổ sung trên seen

Ba công trình thu hẹp phạm vi có thể tuyên bố. Mohebbi và cộng sự đã triệt value của token trong khi giữ query, key và trọng số attention, rồi đo khoảng cách cosine giữa hai đầu ra để giải thích việc trộn ngữ cảnh. DOLG đã dùng thành phần của đặc trưng cục bộ vuông góc với đặc trưng toàn cục của chính ảnh trong một hệ retrieval có huấn luyện. TraceCLIP đã viết tường minh đóng góp của từng patch vào CLS của CLIP đóng băng, rồi dùng các đóng góp để định vị và phân đoạn. Nét riêng của thí nghiệm này là dùng lần đọc triệt **cả nhóm patch** để tạo hướng tham chiếu ở **sau MLP, LayerNorm và visual projection**, rồi dùng phần vuông góc của embedding gốc làm descriptor toàn ảnh cho sketch–photo retrieval. [Value Zeroing, §3.2](https://aclanthology.org/2023.eacl-main.245/) · [DOLG, hình 4](https://openaccess.thecvf.com/content/ICCV2021/papers/Yang_DOLG_Single-Stage_Image_Retrieval_With_Deep_Orthogonal_Fusion_of_Local_ICCV_2021_paper.pdf) · [TraceCLIP, phương trình 1–2](https://arxiv.org/html/2607.26107v1)

Lượt hậu kiểm ngày 05/12/2026 dùng đúng 2.048 sketch và 4.096 photo thuộc 32 lớp seen của lần chọn cấu hình, seed 42, hai T4, cùng checkpoint và evaluator. Mỗi cách đọc được áp dụng cho cả hai miền. Với đối chứng lấy từ TraceCLIP, cộng 49 đóng góp tuyến tính theo phương trình 1–2 ở block cuối, chuẩn hóa thành một vector cho mỗi ảnh và so cosine. Đây là phần đọc thị giác được chuyển sang SBIR. Bản phân đoạn gốc còn dùng embedding văn bản và hiệu chỉnh quan hệ không gian.

| Cách đọc trên cùng tập seen | mAP@all (%) | P@100 (%) |
|---|---:|---:|
| Embedding CLIP gốc | 24,49 | 27,65 |
| Chỉ dùng hướng tham chiếu r | 6,39 | 6,74 |
| Chiếu bỏ hướng CLS đọc ngay trước block 12 | 30,18 | 33,74 |
| Chiếu bỏ tham chiếu triệt cả value của CLS và patch, giữ bias, residual và MLP | 31,52 | 35,82 |
| Lấy hiệu hai embedding đơn vị u − r, rồi chuẩn hóa | 45,65 | 49,25 |
| Phương pháp đã khóa | 47,36 | 50,54 |
| Gộp trực tiếp các đóng góp patch→CLS theo phương trình 1–2 của TraceCLIP | **50,38** | **52,23** |

Giữ phần self-value của CLS khi tạo tham chiếu đem lại **15,84 điểm mAP** so với triệt cả self-value lẫn patch value. Trên cùng hai embedding, lợi ích của phép chiếu so với phép trừ là **1,71 điểm** (khoảng 95% theo lớp từ 1,16 đến 2,33). Cách gộp trực tiếp lấy từ prior art lại cao hơn phương pháp đã khóa **3,02 điểm** (từ 1,49 đến 4,65). Kết quả này ủng hộ giá trị nghiên cứu của phép phân tích đường patch→CLS, đồng thời làm yếu lập luận rằng cần công thức chiếu hiện tại để khai thác đường truyền đó. So sánh trực tiếp mới chỉ đo trên seen. Thứ tự giữa hai phương pháp trên unseen còn chưa xác định. [Mã đối chứng](../../../experiments/cls_patch_selectivity/novelty_seen.py) · [Số liệu và khoảng tin cậy](novelty-summary.json) · [Kết quả từng truy vấn](novelty-queries.npz)

## Dữ liệu, lựa chọn và tái lập

1. Dùng tập phát triển đã có gồm 32 lớp Sketchy seen, 2.048 sketch và 4.096 photo. Bốn cách đọc đã nêu trước cho 24,49% mAP@all với baseline, 34,11% với ưu tiên vị trí, 10,70% với attention đều và **47,36%** với tham chiếu triệt thông điệp patch. Khóa cấu hình hai phía cùng hash mã trước khi chấm bất kỳ metric unseen nào. Bảng kết quả độc lập với lựa chọn này. Các benchmark từng được dùng để thăm dò trong lịch sử dự án. [Giao thức trước khi chấm](../../../experiments/cls_patch_selectivity/protocol.md)
2. Hai Tesla T4 chia nhau 87.625 ảnh phân biệt, batch 128 mỗi GPU. Dùng RGB 224 × 224, resize bilinear và chuẩn hóa CLIP như loader cũ. Danh sách split và evaluator lấy từ repository. Với Ext-2, AP@200 là trung bình precision tại các vị trí đúng **trong** top 200 theo TorchMetrics. Kaggle có TorchMetrics 1.9.0. Thân hai hàm metric và hai hàm kiểm tra đầu vào khớp với bản 1.8.2 của dự án sau chuẩn hóa cú pháp. [Split và tiền xử lý](../../../tf_sbir/data.py) · [Evaluator](../../../tf_sbir/metrics.py)
3. Tính lại **toàn bộ embedding và thứ hạng** bằng mã suy luận riêng, dùng block cuối nguyên bản cho Baseline 2. Sai lệch tuyệt đối mAP phương pháp dưới **0,001 điểm phần trăm** trên từng split unseen. Kiểm tra số học cũng so từng ảnh khi chạy riêng và trong batch, kiểm tra đồng nhất thức attention, và so hash trọng số trước/sau. Hai lượt dùng cùng checkpoint OpenAI với SHA-256 `40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af`.

Trong phiên Kaggle đã nối, có thể chạy lại từ thư mục `/kaggle/working/cls-patch-selectivity`. Khi khởi tạo phiên mới, giải nén gói bên dưới để có cùng cây mã nguồn và gắn lại hai dataset cùng checkpoint. Lệnh sau tự nhận số GPU, chạy đánh giá seen, khóa cấu hình, chấm ba split và lặp lại hai hàng chính qua API suy luận.

```bash
python experiments/cls_patch_selectivity/run_kaggle.py --full-replay
```

Để dùng riêng encoder, `pixels` là tensor RGB đã qua `tf_sbir.data.normal_transform()`. Có thể tính embedding photo trước, rồi mã hóa từng sketch khi cần.

```python
from tf_sbir.patch_delivery import PatchDelivery

encoder = PatchDelivery(checkpoint)
photo_embeddings = encoder(photo_pixels)
sketch_embeddings = encoder(sketch_pixels)
cosine_scores = sketch_embeddings @ photo_embeddings.T
```

Gói bằng chứng chứa mã chạy, khóa cấu hình, đường dẫn từng mẫu theo thứ tự chấm, AP và precision từng truy vấn, cặp photo đối chứng, log và checksum. SHA-256 của gói là `15a0c471737f9f8641cbc5ea0cfe5dfe790c99fb936ae32ff3d0012ef364251d`. [Tải mã và kết quả gốc](evidence.zip)
