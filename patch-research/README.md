# Đối sánh trực tiếp một sketch với từng photo

[Mục tiêu cập nhật ngày 02/01/2027](GOAL.md) ưu tiên cải thiện điểm của chính cặp sketch–photo trên CLIP ViT-B/32 đóng băng. Dừng phát triển gallery diffusion và các cơ chế truyền thông tin từ ảnh khác để thay đổi điểm cặp. Dùng FP và P376 làm hai đối chứng trực tiếp.

[Phân tích truy vấn không có ảnh đúng](MISSED_INTENTS_RESULTS.md) · [Kiểm tra evaluator](ADDRESS_METRIC_RESULTS.md) · [Đối chứng trực tiếp](WORD_GEOMETRY_RESULTS.md)

## Lịch sử nghiên cứu chọn patch dựa vào gallery

Các kết quả bên dưới được giữ theo giao thức tại thời điểm chạy. Xem [phân loại kết quả](GOAL.md#các-kết-quả-được-phân-loại-lại) trước khi sử dụng làm mốc so sánh.

[CLS và các patch khác đóng góp ra sao vào truy hồi?](INPUT_PATHS_RESULTS.md) · [Giao thức](INPUT_PATHS_PROTOCOL.md) · [Tái lập](INPUT_PATHS_REPLAY.md). Khi xét mọi vị trí, thay CLS của ảnh trắng bằng CLS của sketch giúp ô có nét thêm 5,94 / 5,09 điểm AP và ô trắng thêm 1,51 / 1,21 điểm. Thứ tự đảo chiều trong nhóm chọn theo nhãn mà ô trắng thắng ở nửa gallery nguồn. Bộ chọn dựa vào giao hai danh sách photo chỉ đạt 16,27 / 13,63 mAP, thấp hơn chọn đều. Dừng bộ chọn này.

[Cấu trúc nét và lựa chọn patch](INK_ORDER_RESULTS.md) · [Giao thức](INK_ORDER_PROTOCOL.md) · [Tái lập](INK_ORDER_REPLAY.md). Xáo pixel làm giảm mạnh tỷ lệ nhận đúng lớp. Chọn ô nhạy nhất chỉ đạt 50,45 / 50,41 mAP. Bỏ mọi ô trắng làm mất một số vị trí tốt trên Ext-1. Khi dùng nhãn để chọn ở một nửa gallery rồi chấm trên nửa còn lại, hiệu quả giữ ô trắng ở Ext-2 còn bất định. Dừng bộ chọn theo độ nhạy.

[49 patch cùng đề xuất photo](CORETRIEVAL_RESULTS.md) · [Giao thức](CORETRIEVAL_PROTOCOL.md) · [Tái lập](CORETRIEVAL_REPLAY.md). Trong nhóm khó, có ít nhất hai vị trí nhận ra cùng lớp đúng trên hai nửa gallery ở 41,45% và 47,39% sketch. Đối tượng sai cũng lặp mạnh. Dừng cách đếm phiếu vì độ phủ thấp hơn FP và đối chứng trộn.

[Nghiên cứu đối tượng cạnh tranh](RIVAL_RESULTS.md) · [Giả thuyết và đối chứng](RIVAL_PROTOCOL.md). Dừng cách đổi từng cặp ảnh bằng kiểm chứng patch. Mức thay đổi so với QG là −0,084 và −0,056 điểm mAP. Phần cuối báo cáo phân tích tín hiệu còn lại khi cả hai top 200 đều bỏ lỡ lớp đúng.

[Thử nghiệm mở rộng với từ điển CLIP và lân cận photo](COUNTEREVIDENCE.md)

Mỗi truy vấn là một sketch RGB. OpenAI CLIP ViT-B/32 đóng băng, không thêm mô hình, không dùng nhãn, tên lớp hay sketch khác khi chọn. Cần đọc gallery trước khi chọn patch. Kết quả dùng cùng cấu hình cho hai split phát triển Sketchy. Cấu hình được chọn sau khi khảo sát cả hai split.

| Truy vấn | Ext-1 mAP@all | P@100 | Ext-2 mAP@200 | P@200 |
|---|---:|---:|---:|---:|
| FP | 69,159 | 76,854 | 64,692 | 61,531 |
| Một patch do gallery chọn | **74,358** | **79,521** | **69,795** | **67,669** |
| Tâm 200 ảnh để truy hồi trực tiếp trong gallery đã trừ trung bình | 78,674 | 80,165 | 69,245 | 67,756 |

Mức tăng so với FP là +5,199 và +5,104 điểm. Khoảng 95% theo lớp là [4,00, 6,50] và [2,71, 7,35], dùng 10.000 lần bootstrap ghép cặp, seed 42. Cận dưới chưa đạt +5. Chạy lại từ RGB với bộ chấm KD-SBIR cho 14.179 và 12.694 sketch cho cùng chuỗi chỉ số patch với lần chấm từ vector. Xem [Ext-1](patchstudy/selrgb_1.json) và [Ext-2](patchstudy/selrgb_2.json).

[Kiểm tra trần chọn patch](PATCH_IDENTITY.md) · [Kết quả và quyết định về quy tắc chuyển nhánh](PATCH_SKEW.md)

## Cách chọn

1. Mỗi photo có một vector FP đơn vị g. Lưu trung bình μ, hiệp phương sai mẫu C của gallery và các hướng h = normalize(g − μ).
2. Giữ 12 trong 49 patch gần FP của sketch nhất theo cosine. Mỗi patch là một vector 512 chiều đã tích hợp ngữ cảnh qua 11 block. Không suy diễn nó là một bộ phận vật thể.
3. Với vector FP sketch f, lấy 200 ảnh có (f − μ)ᵀg lớn nhất. Gọi u là trung bình các h của chúng. Chọn tập R gồm 400 ảnh có uᵀh lớn nhất.
4. Với từng patch p, tính (pᵀ(mean(g trong R) − μ)) / sqrt(pᵀCp). Đại lượng này đo mức patch ưu tiên nhóm R so với toàn gallery, theo đơn vị độ lệch chuẩn cosine của chính patch. Tính từ các thống kê có sẵn giúp tránh xếp hạng riêng từng patch.
5. Chọn patch có điểm cao nhất. Xếp hạng lại toàn bộ photo bằng đúng cosine pᵀg. Kết quả không trộn thêm điểm FP hoặc tâm ảnh. Hàm [retrieve_one](patchstudy/selindex.py) trả chỉ số patch 0–48 và một điểm cho từng photo.

## Kiểm chứng và giới hạn

Trong 32 cấu hình khảo sát, 12 ứng viên, 200 ảnh khởi đầu và 400 ảnh tham chiếu đạt trung bình mAP hai split cao nhất. Mức tăng trên toàn lưới từ 4,38 đến 5,35 và từ 3,82 đến 5,10 điểm. Khoảng tin cậy mô tả cấu hình cố định, chưa hiệu chỉnh việc chọn trên dữ liệu phát triển. Xem [lưới Ext-1](patchstudy/selscale_1.json) và [Ext-2](patchstudy/selscale_2.json).

- Chia ngẫu nhiên gallery thành hai nửa theo chỉ số, dùng nửa A để chọn patch rồi tìm trên B. Mức tăng so với FP cùng nửa là 5,06 và 5,40. Đảo chiều được 5,21 và 5,64. Hai nửa dùng 100 ảnh khởi đầu và 200 ảnh tham chiếu. Đây là kiểm tra tách ảnh, các lớp vẫn trùng nhau. [Ext-1](patchstudy/selcheck_1.json) và [Ext-2](patchstudy/selcheck_2.json).
- So với FP, 24/25 và 18/21 lớp tăng. Các lớp giảm gồm ray (−1,75), bat (−5,62), saw (−9,80), scissors (−1,89), ba lớp sau ở Ext-2. Có 752 và 1.348 sketch bị giảm ít nhất 10 AP.
- Khi ít hơn một nửa trong 200 ảnh khởi đầu cùng lớp với sketch, mức tăng chỉ là −0,01 trên 3.158 sketch Ext-1 và +0,54 trên 4.407 sketch Ext-2. Nhóm còn lại tăng 6,69 và 7,53 điểm. Chỉ dùng nhãn để phân tích sau khi chấm. Loại toàn bộ ảnh khởi đầu lẫn ảnh tham chiếu khỏi phần xếp hạng, P@200 vẫn tăng 7,30 và 7,86 điểm so với FP. [Ext-1](patchstudy/selheld_1.json) và [Ext-2](patchstudy/selheld_2.json).
- So với mở rộng truy vấn trực tiếp bằng tâm nhóm ảnh, điểm giảm 4,32 trên Ext-1. Chênh +0,55 ở Ext-2 có khoảng 95% từ −1,94 đến +3,23. Không thể kết luận chọn patch vượt đối chứng này.

## Phân tích cơ chế

Đổi 400 ảnh tham chiếu thành ảnh ngẫu nhiên có hoàn lại cho 48,57 và 47,98. Dùng cosine với tâm nhóm ban đầu để chọn patch cho 73,45 và 69,03. Bỏ chuẩn hóa theo độ lệch chuẩn còn 73,93 và 69,43. Tác động của chuẩn hóa nhỏ hơn nhiều so với việc xác định nhóm ảnh. [Đối chứng Ext-1](patchstudy/selcontrols_1.json) và [Ext-2](patchstudy/selcontrols_2.json).

Trong hai nửa gallery ngẫu nhiên, bộ chọn đồng ý về vị trí trên 92,70% và 88,18% truy vấn. Khi độ tập trung của 200 ảnh khởi đầu thấp, rủi ro mất ít nhất 10 AP tăng nhưng nhiều truy vấn cũng được cải thiện mạnh. Nếu giữ FP cho 25% có độ tập trung thấp nhất, mức tăng trung bình chỉ còn 2,89 và 3,21. Phân vị là phép phân tích hậu kiểm. Không dùng phân vị đó khi truy vấn. [Ext-1](patchstudy/selrisk_1.json) và [Ext-2](patchstudy/selrisk_2.json).

Chọn patch rồi mở rộng bằng 200 ảnh do patch tìm được đạt 78,94 và 70,79. So với mở rộng trực tiếp, chênh +0,27 và +1,55 đều có khoảng 95% chứa 0. Không gán điểm số của phép mở rộng này cho truy hồi chỉ bằng patch. [Ext-1](patchstudy/selverify_1.json) và [Ext-2](patchstudy/selverify_2.json).

Phản hồi giả liên quan và mở rộng truy vấn có tiền lệ, trong đó có [Chum và cộng sự, ICCV 2007](https://www.microsoft.com/en-us/research/publication/total-recall-automatic-query-expansion-with-a-generative-feature-model-for-object-retrieval/). Giả thuyết đáng theo đuổi là dùng độ phân biệt chuẩn hóa để chọn một token của sketch gốc. Kết quả chưa chứng minh tính mới theo nghĩa ưu tiên công bố hay lợi thế nhất quán của token so với mở rộng truy vấn.

## Tái lập từ ảnh RGB

Dùng Linux CUDA với `libseccomp.so.2` và các thư viện trong `../requirements.txt`. Các phiên bản đã chạy trên T4 được ghi trong `patchstudy/selrgb_1.json`. `FP_ROOT` chứa `photo/<class>` và `sketch/<class>` của Sketchy. `FP_CLIP` trỏ đến checkpoint JIT ViT-B/32 của OpenAI. `ab_src/config.json` lưu mã băm trọng số, danh sách ảnh và pixel gallery. Đặt biến môi trường trước khi chạy. Tiến trình đánh giá trên Linux chặn tạo socket Internet.

```bash
cd patch-research
export FP_ROOT=/path/to/Sketchy
export FP_CLIP=/path/to/ViT-B-32.pt
export PYTHONPATH="$PWD/ab_src${PYTHONPATH:+:$PYTHONPATH}"
python -Bu patchstudy/selrgb.py
```

Hai tệp `selrgb_1.json` và `selrgb_2.json` được tạo ở thư mục chạy. Trong `metric`, các hàng lần lượt là FP, patch đã chọn, mở rộng truy vấn. Mỗi hàng chứa mAP và precision theo phần trăm. So `picked` với bản tham chiếu trong `patchstudy/` để kiểm tra vị trí đã chọn. Cách này không cần các bảng AP oracle, bộ nhớ đệm hay cầu nối notebook. Các script nghiên cứu như `selcheck.py`, `selcontrols.py` dùng bộ nhớ đệm ngoài Git. Khi cần tái tạo, chạy trong một thư mục trống, theo thứ tự `gallery_fp`, `phmax`, `pair47`, `selcache2`, `allpatch`, rồi tới script phân tích. Với mỗi tên, chạy `python -Bu /path/to/patchstudy/NAME.py > NAME.log 2>&1` để lưu cả nhật ký mã băm. Cần giữ `PYTHONPATH` trỏ tới `ab_src` như trên.

## Hướng của patch có quan trọng không?

Giữ nguyên FP, 12 ứng viên, cosine với FP, cosine giữa các patch và cùng tập ảnh tham chiếu. Cho bộ chọn chạy lại sau mỗi biến đổi trực giao. Thí nghiệm này kiểm tra liệu hình học nội bộ sketch có đủ để giải thích kết quả. Các vector biến đổi là đối chứng tổng hợp.

| Biểu diễn | Ext-1 | Ext-2 |
|---|---:|---:|
| Patch gốc | 74,36 | 69,80 |
| Đảo dấu thành phần vuông góc với FP và chọn lại | 72,61 | 67,88 |
| Xoay ngẫu nhiên giữ FP cố định và chọn lại, trung bình ba lần | 70,90 | 66,55 |

Với f và p đã chuẩn hóa, phép đảo là 2(pᵀf)f − p. Trong đối chứng ngẫu nhiên, dùng QR của ma trận Gaussian rồi phản xạ để đưa FP trở về hướng cũ. Seed 42, 43, 44. Sai số lớn nhất của FP hoặc ma trận Gram dưới 0,000003. Patch thật hơn phép đảo 1,74 [1,07, 2,50] và 1,91 [0,69, 3,29] điểm. So với trung bình ba lần xoay, mức tăng là 3,45 [2,57, 4,46] và 3,25 [1,68, 4,92]. Các hướng tổng hợp vẫn vượt FP khi được chọn bằng gallery. Kết quả cho thấy hướng của token gốc có ích, chưa tách được ngữ nghĩa vật thể khỏi cấu trúc chung của không gian CLIP.

[Đảo](patchstudy/selmirror.py) · [Xoay](patchstudy/selrotate.py) · [Kết quả Ext-1](patchstudy/selrotate_1.json) · [Ext-2](patchstudy/selrotate_2.json)

Trên nửa gallery không tham gia chọn, ghép hạng 1–2, 3–4, …, 199–200 theo điểm mở rộng. Chỉ xét cặp gồm một ảnh đúng và một ảnh sai. Lấy trung bình trong từng truy vấn rồi giữa truy vấn. So với FP, patch tăng 0,30 [−3,93, 5,05] điểm phần trăm trên 5.617 truy vấn Ext-1 và 6,45 [2,34, 10,33] trên 8.087 truy vấn Ext-2. [Phép đo](patchstudy/seladjacent.py). Các kiểm tra này chạy trên Tesla T4 cùng mã chọn ở commit 18a4ac05.

## Cùng một nhóm ảnh làm chuẩn giúp giảm số lần chọn sai nghiêm trọng

Đối chứng lấy 400 photo có cosine cao nhất của chính từng patch. Cả hai cách đều xét cùng 12 patch, dùng cùng cách chuẩn hóa và chấm toàn gallery bằng một patch. Đây là đối chứng lấy cảm hứng từ [phân tích chất lượng truy vấn trong repo](../docs/TRAINING_FREE_LITERATURE_VI.md), không tái lập nguyên bộ xếp hạng nhiều góc nhìn.

| Cách chọn | mAP Ext-1 | mAP Ext-2 | Số sketch mất ít nhất 10 AP so với FP trên Ext-1 | Ext-2 |
|---|---:|---:|---:|---:|
| Mỗi patch có 400 ảnh riêng | 74,51 | 68,06 | 1.028 | 1.943 |
| 400 ảnh chung | 74,36 | 69,80 | 752 | 1.348 |

Mức giảm tỷ lệ mất ít nhất 10 AP là 1,95 [0,83, 3,25] và 4,69 [2,25, 7,39] điểm phần trăm. Nhóm ảnh chung loại được 539 và 969 trường hợp giảm mạnh, đồng thời phát sinh 263 và 374 ca mới. Cả hai chiều khi tách đôi gallery đều cho mức giảm với cận dưới dương ở ngưỡng 5, 10 và 20 AP. Chênh mAP trung bình có khoảng 95% chứa 0 trên cả hai split. Bằng chứng rõ nhất nằm ở việc giảm những lần lựa chọn làm AP giảm mạnh. Các phép đo là hậu kiểm trên hai split phát triển, chưa điều chỉnh cho việc thử nhiều giả thuyết.

[Mã](patchstudy/selqppcheck.py) · [Ext-1](patchstudy/selqppcheck_1.json) · [Ext-2](patchstudy/selqppcheck_2.json)


## Liên hệ với các nghiên cứu trước

Phần này đối chiếu tóm tắt công bố và tài liệu của repo. Phạm vi tìm kiếm chưa đủ để tuyên bố đầu tiên.

- [ZSE-SBIR, CVPR 2023](https://doi.org/10.1109/CVPR52729.2023.02236) học cách tạo token vùng và đối sánh hai phía. Ở đây, gallery chỉ lưu FP toàn ảnh. Một trong 49 token có sẵn được chọn cho toàn bộ truy vấn.
- [iQPP, SIGIR 2023](https://doi.org/10.1145/3539618.3591901) nghiên cứu dự đoán chất lượng truy vấn ảnh. [WRIG](https://doi.org/10.1145/3545112) dùng phân bố điểm của các biến thể truy vấn. [Chọn biến thể bằng QPP, SIGIR 2026](https://doi.org/10.1145/3805712.3808571) xét lựa chọn giữa các diễn đạt của cùng nhu cầu tìm kiếm. Ba công trình đặt tiền lệ cho việc chấm chất lượng ứng viên.
- [Modeling the Visual Ambiguity of Human Sketches, CVPR 2026](https://doi.org/10.1109/CVPR54509.2026.01575) xử lý sự mơ hồ trong giám sát sketch–photo. Trong nghiên cứu hiện tại, sai lệch ở nhóm ảnh khởi đầu là giới hạn đo được khi truy vấn.

**Vì sao dùng chung tập R?** Gọi s là vector điểm cosine của một patch trên N photo và b là vector nhị phân đánh dấu m ảnh trong R. Với độ lệch chuẩn mẫu và phương sai khác 0, tương quan Pearson giữa s và b bằng điểm chọn patch ở bước 4 nhân với √(Nm / ((N−1)(N−m))). Hệ số này cố định cho mọi patch. Ta đang chọn patch có phân bố điểm tương quan mạnh nhất với cùng một chỉ báo nhóm ảnh. Nếu từng patch tự tạo nhóm, nó có thể đạt điểm cao bằng cách ủng hộ một nhóm ảnh khác hẳn. Việc dùng chung nhóm làm giảm số ca mất AP lớn trong thí nghiệm trên, đồng thời có thể giữ lại sai lệch của FP. Tương quan và mở rộng truy vấn đều là công cụ đã biết. Phần cần kiểm chứng sâu hơn là giá trị của cách chọn token này trên một benchmark độc lập.
