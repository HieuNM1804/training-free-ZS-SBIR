# Vì sao CLIP chọn cùng một photo cho những sketch khác nhau?

**Kết luận thực nghiệm.** CLIP ViT-B/32 chứa thông tin phân biệt vật thể, nhưng một số photo có lợi thế trên nhiều truy vấn. Ở đầu vào, vị trí tương đối của các vùng ít chi tiết và nhiều chi tiết trong sketch đã mang thông tin về ảnh mẫu. CLIP cần xử lý sâu hơn ở phía photo để tạo quan hệ giữa các vùng khớp với tín hiệu này. Đến đầu ra, truy vấn qua từ giảm mạnh mức ưu tiên một số photo. Tuy nhiên một từ phụ có thể kéo cả nhóm photo sai lên đầu bảng. Ba hiện tượng này được đo riêng. Chưa có bằng chứng rằng một cơ chế duy nhất giải thích cả ba.

## 1. Kết quả với hai câu mô tả đã quy định

**Đính chính về văn bản.** [Tái tạo 601 vector ở từng miền](results/fixed-prefix-routing/README.md) xác định được hai câu trong bảng cũ là `a sketch of a {t}.` và `a photo of a {t}.` Tôi đã ghi nhầm hai câu này trong tài liệu. Bảng dưới dùng đúng `a drawing of a {t}.` và `a photo of the {t}.` cho cả B1 và phương pháp, dựng lại hình học B1 và mọi nhánh dùng từ, giữ nguyên ảnh và tham số. Mọi kết quả từ bảng cũ được tách riêng ở dưới.

| Cặp quy định | Ext-1 mAP@all | Ext-2 mAP@200 | TU mAP@all | Trung bình đều |
|---|---:|---:|---:|---:|
| B1 mạnh, k = 601, β = 30 | 68,803 | 69,727 | 69,996 | 69,509 |
| Đọc patch bằng bộ lọc cố định và kết hợp B1 | 77,006 | 75,660 | 74,800 | 75,822 |
| Thêm kiểm chứng bằng các tên còn lại | **77,040** | **75,735** | **74,836** | **75,870** |
| Chênh lệch với B1 mạnh | +8,237 | +6,008 | +4,840 | +6,362 |

Trung bình tăng 6,362 điểm so với B1 cùng prompt, khoảng 95% theo lớp [4,374, 8,377]. TU còn thấp hơn 75 khoảng 0,164 điểm. Thêm phần kiểm chứng theo tên vào hệ đã có chỉ tăng 0,048 [−0,029, 0,136] điểm. Khi so với B1, số lượt không có ảnh đúng trong cửa sổ precision thay đổi −31 / +38 / +30. [Đối chiếu từng truy vấn và số lớp](results/fixed-prefix-routing/paired.csv) · [Khóa trước TU](results/fixed-prefix-routing/results/prompt-lock.json).

[Phân rã bên trong encoder văn bản](results/fixed-prefix-routing/paths.md) giải thích vì sao không thể suy từ mức attention lên khả năng phân biệt tên. Khi chuyển từ tiền tố sketch sang photo, 78,27% năng lượng chênh lệch vector là một dịch chuyển chung bị softmax triệt tiêu ở đầu đọc cosine trực tiếp. Trong phần còn lại, 85,14% theo tích vô hướng đến từ nội dung truyền qua value, 11,40% từ phân bổ giữa năm token đầu và 3,46% từ tổng trọng số của năm token này.

### Phần nào mang lại mức tăng?

[B1 nhân xác suất trùng từ của CLIP gốc](results/fixed-prefix-routing/contrasts.md) đạt 73,502 điểm mà không cần mốc seen. Phép nhân này đã giải thích 3,993 trong tổng 6,362 điểm tăng nếu đặt trước các thay đổi khác. Phần còn lại giúp tăng 2,368 [0,252, 4,484] điểm, gồm cả tác động của việc sử dụng 4.096 mốc seen. Kiểm tra đồng thời năm so sánh cho thấy đổi bộ đọc thị giác tăng 0,513 [0,082, 0,945] điểm khi giữ các phần khác cố định. Bước kiểm chứng theo tên có tác dụng nhỏ trong phân biệt ảnh cùng lớp, chưa đủ bằng chứng về mAP. Đây là các so sánh sau khi đã thăm dò nhiều phương pháp.

![Đóng góp của hệ thống và của từng thay đổi](results/fixed-prefix-routing/contrasts.png)

### Bảng cũ và các đối chứng đã chạy với bảng đó

| Một cấu hình dùng chung cho ba bộ | Ext-1 mAP@all | Ext-2 mAP@200 | TU mAP@all | Trung bình đều |
|---|---:|---:|---:|---:|
| B1 gốc, k = 8 | 66,652 | 68,443 | 68,066 | 67,720 |
| B1 mạnh, k = 601 | 68,460 | 69,887 | 69,852 | 69,400 |
| B1 mạnh × đồng thuận từ của CLS | 74,322 | 71,549 | 74,154 | 73,342 |
| Gộp bằng chứng patch trước khi đối chiếu B1 | 76,104 | 75,256 | 74,437 | 75,266 |
| Đối chiếu B1 tại từng patch rồi gộp | 76,348 | 75,121 | 74,689 | 75,386 |
| Chặn lần đọc trước trên đường thị giác | 76,455 | 75,184 | 75,218 | 75,619 |
| Đọc 49 patch bằng bộ lọc cố định của CLIP | 76,964 | 75,498 | 75,216 | 75,893 |
| Thêm quan hệ giữa 49 patch vào xác suất trùng từ | 76,957 | 75,522 | 75,227 | 75,902 |
| Bộ lọc cố định và kiểm chứng bằng các từ còn lại | **76,999** | **75,575** | **75,278** | **75,950** |
| Chênh lệch của hàng trên với B1 mạnh | +8,538 | +5,688 | +5,426 | +6,551 |

Ba cấu hình cuối vượt 75 trên từng bộ. Tính trung bình và chênh lệch trước khi làm tròn. Trung bình trộn các ngưỡng AP khác nhau. Hai split Sketchy có bốn lớp chung. Mỗi lần chuyển sang TU đều đã khóa trước [bộ lọc cố định](results/static-patch-read/results/transfer-lock.json), [bản thêm cấu trúc](results/structure-conditioned-agreement/results/posterior-transfer-lock.json) hoặc [bản kiểm chứng từ](results/conditional-name-residual/results/transfer-lock.json). Nghiên cứu đã quan sát TU trong các đợt trước, nên phép đo này kiểm tra chuyển giao lặp lại. Chưa có tập kiểm định độc lập.

[Bộ lọc cố định, cách chạy từ pixel và độ bất định](results/static-patch-read/README.md) dùng một CLIP cố định, một ảnh gốc, 601 danh từ Open Images với một prompt cho mỗi miền và 4.096 mốc photo seen không nhãn. B1 mạnh dùng β = 30, cùng checkpoint và toàn bộ dữ liệu. Cấu hình kết hợp dùng β = 10 cho phân bố nguồn và β = 30 cho vector text, theo lựa chọn trước trên Sketchy. Không dò k hoặc β trong đợt nghiên cứu này.

**Mức tăng nào thuộc về phần mới?** Nhân B1 với trùng từ tăng trung bình 3,942 điểm. Bản bộ lọc cố định hơn đối chứng đó 2,551 điểm. Riêng việc đổi thứ tự gộp ở [phương pháp cục bộ](results/local-lexical-agreement/README.md) tăng 0,120 điểm trung bình. [Phép phản chiếu](results/layernorm-fiber/README.md) có hai bất biến kiểm tra được, nhưng khoảng tin cậy của mức tăng riêng chứa 0 trên cả ba bộ. Bộ lọc cố định tăng trung bình 0,507 điểm so với đối chứng cục bộ và 0,274 điểm so với [bản chặn lần đọc trước](results/early-write-ablation/README.md). So với bản chặn, mức tăng có khoảng 95% nằm trọn phía dương trên Ext-1. Hai bản gần như hòa trên TU. [Mức tăng 6,493 điểm so với B1 mạnh](results/static-patch-read/comparison.csv) là của toàn cấu hình.

**Kiểm chứng từng từ bằng các từ còn lại.** [Lần chạy lại từ pixel](results/conditional-name-residual/comparison.csv) cho thấy mAP trung bình tăng 0,057 điểm so với bộ lọc cố định và 0,048 điểm so với bản thêm cấu trúc. Cả hai so sánh đều có khoảng 95% chứa 0 trên từng bộ. So với bộ lọc cố định, tỷ lệ photo mẫu thắng một photo khác cùng lớp tăng 0,265 [0,088, 0,438] / 0,182 [0,058, 0,300] điểm phần trăm. Số mẫu trong top 10 tăng từ 417 / 494 lên 443 / 505, dưới bản thêm cấu trúc. Hai phương án đều phát triển từ bộ lọc cố định và chưa được cộng với nhau. Trên cả hai split, một đối chứng chỉ gỡ từng từ và chuẩn hóa lại đạt mAP cao hơn ứng viên. Chưa chứng minh phần chiếu theo prompt là cần thiết cho mAP. Mức tăng 6,551 điểm thuộc về toàn cấu hình.

[Kiểm tra độ nhạy theo lớp](results/conditional-name-residual/sensitivity.csv) cho bốn lớp chung giữa các split Sketchy cùng số lần xuất hiện khi lấy mẫu lại. Mức tăng trung bình ba giao thức có khoảng 95% là [4,679, 8,420] điểm so với B1 và [−0,029, 0,162] so với bộ lọc cố định. Phép thử giữ nguyên thứ hạng và kết quả của từng truy vấn. Nó không tính đến quá trình chọn phương án qua nhiều vòng nghiên cứu.

**Tác động khi thêm cấu trúc.** [Dùng quan hệ giữa patch để điều chỉnh xác suất trùng từ](results/structure-conditioned-agreement/README.md) tăng mAP trung bình 0,009 điểm so với bộ lọc cố định. Cả ba khoảng 95% của chênh lệch đều chứa 0. Trên Sketchy, số sketch có đúng photo mẫu vào top 10 tăng từ 417 / 494 lên 604 / 646, tỉ lệ thắng một photo khác cùng lớp tăng 1,568 / 1,471 điểm phần trăm. Nhân trực tiếp với một nhân Gaussian trên cấu trúc tìm trúng nhiều mẫu hơn, 1.186 / 1.114, nhưng cho mAP thấp hơn 0,101 / 0,001 điểm. Mức tăng trung bình 6,502 so với B1 mạnh chỉ có ý nghĩa khi nói về toàn bộ hệ thống.

![So sánh bộ lọc cố định với B1 và các đối chứng mạnh hơn](results/static-patch-read/contrasts.png)

Các phép chẩn đoán trong mục 2–4 dùng cấu hình cục bộ cũ làm đối chứng trừ khi ghi rõ cấu hình mới. Có sai khác dưới 0,0005 điểm mAP giữa hai lần chạy đối chứng, có thể làm thay đổi chữ số làm tròn cuối.

## 2. Khoảng cách hai miền và biên xếp hạng

[Đối chiếu hạng ảnh mẫu và bốn lớp chung](results/redistribution-text-transfer/rank-audit.md) cho thấy bản khóa tìm đúng ảnh mẫu ở top 10 thêm 32 / 114 lần so với B1 mạnh, nhưng xác suất thắng một photo cùng lớp giảm 2,135 / 1,263 điểm phần trăm. Khoảng 95% chỉ nằm hoàn toàn phía âm trên Ext-1. Trên 17 lớp riêng của Ext-2, mAP@200 đạt 74,194 so với 69,235 của B1. Mức 75,498 là kết quả chính thức trên đủ 21 lớp.

![Phân bố hạng của ảnh mẫu trong cùng lớp](results/redistribution-text-transfer/within-rank.png)

Xét hai sketch q₁, q₂ và hai photo mẫu p₁, p₂. Một sketch ưu tiên ảnh mẫu khi biên a = q₁ᵀ(p₁−p₂) dương, tương tự b = q₂ᵀ(p₂−p₁). Muốn ghép đúng hai cặp chỉ cần a+b > 0. Muốn cả hai truy vấn tự chọn đúng cần (a+b)/2 > |a−b|/2. Thành phần làm một photo dễ thắng ở cả hai truy vấn có thể che phần phân biệt.

- [Toàn bộ cặp trong lớp](results/paired-domain-geometry/README.md) cho 71,43% / 72,54% khả năng ghép đúng dưới ràng buộc một đối một. Khi chọn độc lập, hai sketch cùng chọn một photo ở 82,39% / 82,04% số cặp. Trên toàn gallery, thành phần chung giữa truy vấn chiếm 77,89% / 73,87% tổng bình phương biên của cosine CLS, giảm còn 6,44% / 4,78% với B1.
- [Can thiệp ở attention đầu tiên](results/patch-input-domain/README.md) bỏ riêng đóng góp từ phần hằng của bộ lọc conv1. Khoảng cách hai tâm giảm nhưng mAP ảnh–ảnh giảm 4,17 / 3,62 điểm ở pilot. Can thiệp vào token nhận là patch gây ảnh hưởng lớn hơn can thiệp vào CLS.
- [Điểm cấu trúc chung theo bán kính](results/radial-structure-bias/README.md) có thể bị triệt mạnh. Tỷ trọng bình phương biên chung giảm từ 21,05% / 22,39% xuống 3,07% / 3,69%, nhưng số lượt trúng top 10 chỉ tăng 28 / 6 và mAP pilot kết hợp thấp hơn mốc gốc. Cần kiểm tra cả phần phân biệt bị mất.

### Thay query có khôi phục khả năng phân biệt từng vật thể?

[Đối chiếu từng cặp trước và sau can thiệp](results/cls-ranking-mechanism/README.md) cho kết quả phụ thuộc tiêu chí. Dùng cosine của CLS, cùng chuẩn hóa attention trên 49 patch (AR), chỉ thay query cuối bằng query cố định. Xét hai sketch vẽ hai vật thể cùng lớp và đúng hai ảnh mẫu của chúng.

| Thay đổi theo điểm phần trăm | Ext-1 | Ext-2 |
|---|---:|---:|
| Cả hai tự chọn đúng ảnh | +2,734 [2,063, 3,423] | +3,040 [2,022, 4,252] |
| Cả hai cùng chọn sai | +0,768 | +0,686 |
| Ghép đúng khi mỗi ảnh buộc được dùng một lần | −0,879 [−1,242, −0,496] | −0,379 [−0,754, −0,010] |

Trong số cặp vừa chuyển sang cùng đúng, 95,73% / 96,07% đã ghép đúng được trước đó nhưng cả hai sketch cùng ưu tiên một photo khi tự chọn. Điều này xảy ra ở 65,82% / 67,01% số cặp thất bại ban đầu. Tỷ lệ được cứu ở nhóm này là 12,63% / 13,23% so với 1,09% / 1,10% trong các ca thất bại còn lại.

[Giữ nguyên hai hướng tổng, hiệu rồi chỉ thay góc giữa hai sketch](results/paired-angle-factors/README.md) cho thấy góc mở lớn hơn có thể giúp hai sketch chọn khác ảnh ngay cả khi dấu của biên ghép không đổi. [Lặp lại trong không gian điểm và hạng](results/ordinal-pair-geometry/README.md) giữ nguyên các quyết định từng sketch. Tác động góc dương trên cả bốn cách đo cho phép thay query ở CLS. Khi chỉ xét thông điệp patch, dấu tác động thay đổi theo hệ tọa độ. Phép dựng cặp chỉ phục vụ giải thích, mọi truy vấn thật vẫn độc lập.

## 3. Một hệ số trên mỗi patch giải thích điều gì?

![Ba cách ghép độ sâu cho cùng phép đo cấu trúc](results/relation-origin/depth.png)

Nét vẽ tập trung chi tiết vào khoảng 12 vị trí hiệu dụng, so với 25–26 ở photo. Ở một patch, gọi xᵢ là đầu ra conv1 cộng vị trí sau khi trừ trung bình theo chiều đặc trưng, rᵢ = (‖xᵢ‖²/768 + ε)^(−1/2). Sau hệ số gain, viết phần tử số đã trừ trung bình thành μ + δᵢ. Thành phần chung μ triệt tiêu khi lấy hiệu hai patch trước chuẩn hóa. Sau chuẩn hóa, nó đóng góp (rᵢ−rⱼ)μ. Chỉ riêng kênh này đã tạo ra quan hệ không gian.

[Phép phân rã có dấu](results/depth-asymmetry-controls/README.md) cho thấy phần chứa ‖μ‖² chiếm 91,33% / 91,67% **chênh lệch điểm cấu trúc trung bình giữa ảnh mẫu và photo khác cùng lớp**. Khi giữ đủ các thành phần, hạng của từng photo còn phụ thuộc vào hai phần khác có dấu đối nhau. Không sử dụng tỷ lệ trên để giải thích mAP.

| Đầu đọc cấu trúc | Số truy vấn trúng mẫu top 10 Ext-1 | Ext-2 |
|---|---:|---:|
| Sketch block 8, photo trước block 1 | 99 | 126 |
| Cả hai block 8 | 470 | 528 |
| Sketch trước block 1, photo block 8 | 676 | 769 |
| Dùng chung mẫu số LayerNorm trên cả sketch | 37 | 60 |
| Chỉ giữ 49 số rᵢ phía sketch | 675 | 753 |
| Căn phương sai RGB trong từng patch sketch | 671 | 745 |

Có 633 / 714 lượt trúng chung giữa 49 số và vector đầy đủ. RGB cũng làm tốt, nên dữ liệu chưa cho thấy cần một đặc trưng học sâu phía sketch để đọc bố cục này. [Mô hình xác suất hướng](results/directional-sketch-law/README.md) cho một cách suy ra cosine trên các quan hệ từ độ nhạy của log mật độ. Mở rộng thành tích phân trên toàn miền tham số làm giảm số trúng còn 482 / 561.

[API bất đối xứng và chạy lại từ pixel](results/relation-origin/README.md) kết hợp cấu trúc với điểm chính, tăng số trúng từ 389 lên 1.116 và 437 lên 981. mAP thay đổi −0,112 / +0,017 điểm. [Tách riêng việc dời ảnh mẫu](results/patch-relation-geometry/README.md) ở nhánh 8 × 8 cho thấy chi phí mAP nằm chủ yếu ở thứ tự các photo còn lại. Trên TU không có cặp ảnh mẫu tương ứng để suy rộng chỉ số này theo cùng giao thức.

**Nếu vật thể lệch vị trí thì sao?** [Thử nghiệm bỏ liên hệ tọa độ giữa hai ảnh](results/patch-contrast-subspace/README.md) dùng tương phản nét vẽ để chọn một hướng ở block 8 rồi đo phương sai các patch photo theo hướng đó. Cách này tìm lại ảnh mẫu trong top 10 ở 26 / 7 truy vấn. Tráo vị trí tương phản trước khi chọn hướng lại đạt 73 / 54. [Trừ phần chiếu lên ma trận tán xạ của chính sketch](results/conditional-contrast-geometry/README.md) làm giảm thiên lệch chung nhưng độ chính xác lớp hạng đầu giảm 1,62 / 9,71 điểm phần trăm. Cả hai thử nghiệm đều chưa tách được thông tin về vật thể khỏi phần ưu tiên chung.

### Hai miền dùng thông tin vị trí khác nhau ở đâu?

[Can thiệp vào tám block](results/photo-context-origin/README.md) giữ thông điệp trung bình của chính ảnh và khôi phục riêng phần thay đổi theo vị trí. Khi miền kia ở block 8 gốc, khôi phục phần này trên photo tăng xác suất ảnh mẫu thắng một photo khác cùng lớp 11,581 / 10,581 điểm phần trăm. Khôi phục trên sketch cho −0,059 / −0,577 điểm. Hiệu giữa hai miền dương ở 25/25 và 21/21 lớp. Với sketch, số lượt trúng mẫu top 10 còn giảm 153 trên từng split dù biên cosine trung bình tăng.

Hai đường của attention ảnh hưởng lẫn nhau. Ở photo, thông điệp vừa được cộng thẳng vào trạng thái vừa thay đổi đầu vào MLP. Khi bỏ một trong hai đường ở mọi block, phần lớn lợi ích về thứ hạng ảnh mẫu mất đi. Khi chỉ thay đầu vào MLP ở một block, thêm một vector giống nhau trên 49 patch thường giữ được phần lớn lợi ích. Tác động xuất hiện qua phi tuyến dù phép đo bố cục bất biến khi cộng cùng vector sau block.

### Khi nào sửa tương phản có ích cho thứ hạng?

[Theo dõi 49 hệ số chuẩn hóa từ đầu vào](results/sketch-contrast-transport/README.md) cho thấy một hướng chiếm 43,27 / 43,46% năng lượng thay đổi theo vị trí trong thông điệp attention của sketch ở tám block đầu. Trên photo mẫu chỉ có 14,65 / 15,80%. Chặn thành phần này giúp nhận đúng bố cục hơn nhưng làm mAP thị giác trên pilot giảm 56,90 / 54,07 điểm. Ngay cả khi giữ mọi tích vô hướng giữa token tại block 8, thay hướng kênh cũng có thể làm suy giảm khả năng phân biệt lớp ở đầu ra.

Ở lần đọc cuối, khi thay query của CLS bằng query cố định, cùng hướng trên chiếm 47,91 / 47,21% thay đổi logit của sketch, so với 14,21 / 15,52% trên photo mẫu. [Đặt 12 ràng buộc lên CLS](results/contrast-query-constraint/README.md) khôi phục 84,2 / 92,8% mức tăng mAP thị giác trên pilot chỉ với khoảng 1% bình phương dịch chuyển. Hướng chính của patch cuối đã tái tạo phần lớn hiệu ứng. Khi ghép B1, bản 12 ràng buộc kém thay toàn bộ query 0,047 / 0,064 điểm.

[Đối chứng hướng ngẫu nhiên và hướng từ 4.096 photo seen](results/contrast-query-constraint/README.md) giúp tách chênh lệch năng lượng ở lần đọc cuối. Trên Ext-1, 18,248 điểm phần trăm đã có khi chọn hướng đẳng hướng trước gain LayerNorm. Dùng lần lượt hướng thật từ các mốc bổ sung 12,446 điểm. Dùng hướng của chính ảnh bổ sung 3,011 điểm, tổng là 33,705. Ba phần trên Ext-2 là 17,513, 12,137 và 2,040. Các số này đo chênh lệch năng lượng giữa hai miền. Tác dụng lên AP cần được chấm riêng.

**Phần nào giúp tăng mAP?** Giữ nguyên photo và thay query của sketch. Tách hiệu giữa query cố định và query cuối thành một vector chung m đo từ mốc seen và phần dư khác nhau theo ảnh. Trên pilot 800 / 672 sketch, trung bình theo cả hai thứ tự can thiệp, m đóng góp +1,643 / +2,490 trong tổng +1,708 / +2,502 điểm mAP thị giác. Phần dư đóng góp +0,064 / +0,012, với hai khoảng 95% chứa 0. Chỉ thay mọi query bằng trung bình query cuối của các mốc hầu như không giúp tăng điểm. Điều quan trọng là hướng của vector chung. Vector này vẫn nhân với key riêng của từng ảnh.

![Chênh lệch năng lượng trên toàn tập và tác dụng khi sửa query trên pilot](results/contrast-query-constraint/directions.png)

Trong 35.852 / 34.488 cặp sketch vẽ cùng một photo, bản vẽ có tỉ lệ thay đổi logit dọc hướng này cao hơn được lợi thêm trung bình 0,199 / 0,263 điểm AP thị giác khi sửa thành phần đó, sau khi trừ đối chứng hoán vị. Tác dụng đo trên cả hệ thống là 0,049 / 0,033 điểm. [Dùng cùng tín hiệu để giải thích sự phân bố từng từ trên các patch](results/contrast-lexical-support/README.md) cũng không tăng mAP kết hợp. Hai phương án thay cách đọc CLS và thay hỗ trợ từ dừng ở pilot. Mỗi sketch được chấm độc lập trước khi ghép các bản vẽ để phân tích.

### Hướng chung đọc thông tin gì ở từng ảnh?

[Tách key trung bình của 4.096 photo seen và phần còn lại](results/query-key-dependence/README.md) cho thấy hướng m nói trên tạo ra hai tác dụng. Bản đồ cố định trên 49 vị trí đóng góp +0,677 / +1,156 điểm mAP thị giác. Phản ứng của phần key khác bản đồ trung bình đóng góp +0,967 / +1,338. Đây là phân bổ trung bình theo 24 thứ tự trên hai pilot. Cả bốn khoảng 95% đều dương, nhưng chưa có bằng chứng chắc chắn một phần mạnh hơn phần kia. Phần key còn lại có thể bao gồm cả sai khác đặc trưng của miền sketch.

[Dùng phản ứng theo key để phân bổ lại bằng chứng từ](results/lexical-key-response/README.md) thay đổi từ đứng đầu ở 5,75 / 4,46% sketch ngay cả khi giữ cố định trọng số mỗi head và vector CLIP trung bình. mAP kết hợp giảm 0,015 / 0,196 điểm. Tác dụng của một thay đổi khi dùng cho V chưa dự báo được tác dụng khi chuyển sang cách đọc từ.

### Ưu thế của query cố định phụ thuộc cách tách thông điệp đến đâu?

[Viết lại LayerNorm và phép chiếu mà vẫn giữ nguyên Q, K, V](results/value-origin-invariance/README.md) làm lộ sự phụ thuộc của đầu đọc phụ vào gốc tọa độ. Một độ lệch chung cho mọi ảnh trở thành hiệu ứng phụ thuộc từng ảnh khi chuẩn hóa độ dài trước khi trừ trung bình seen. Trên Ext-2, hai cách viết tương đương của CLIP làm mAP thị giác chênh 0,749 điểm. Số hạng phụ thuộc độ dài đóng góp +1,300 điểm, phần thay ma trận làm trắng đóng góp −0,518 điểm và phần hằng −0,034 điểm. Chênh mAP kết hợp chỉ còn 0,050 điểm.

Khi so sánh riêng query cố định và query cuối của sketch, cả năm cách đọc đều cho mAP thị giác cao hơn với query cố định, từ +1,325 tới +2,023 trên Ext-1 và từ +1,831 tới +3,271 trên Ext-2. Hai cách đọc có bất biến đại số đều không vượt cấu hình gốc về mAP kết hợp trung bình. Không dùng đối chứng có điểm cao để chọn lại gốc tọa độ.

## 4. Vì sao trùng từ tăng mAP mà làm nhiều sketch trượt?

Với hai phân bố từ p và y, W = Σ p(w)y(w). Tỷ số đóng góp của từng từ trong W là r(w) = p(w)y(w)/W. Hiệu giữa log W và trung bình log y theo p bằng KL(p || r). Phần này cho phép một từ chỉ có xác suất vừa phải ở sketch vẫn giải thích photo. Nó có thể giúp xếp nhiều ảnh đúng cùng lớp lên cao, đồng thời nâng ảnh sai có cùng liên tưởng.

| Cấu hình | Trượt Ext-1 / 14.179 | Trượt Ext-2 / 12.694 | Trượt TU / 2.130 |
|---|---:|---:|---:|
| B1 mạnh | 1.075 | 691 | 88 |
| B1 mạnh × trùng từ CLS | 1.351 | 986 | 189 |
| Phương pháp cục bộ | 1.151 | 726 | 106 |
| Thêm chặn lần đọc trước trên đường thị giác | 1.177 | 723 | 111 |
| Bộ lọc cố định trên 49 patch cuối | 1.166 | 710 | 114 |
| Cấu trúc điều chỉnh trùng từ | 1.159 | 704 | 114 |
| Kiểm chứng bằng các từ còn lại | 1.148 | 708 | 109 |

Trượt là không có photo đúng lớp trong top 100 trên Ext-1 và TU, hoặc top 200 trên Ext-2. [Bảng chấm gốc](results/lexical-miss-channel/README.md)

- [Tách ba thành phần của trùng từ](results/lexical-rank-decomposition/README.md) cho thấy nếu bỏ phần KL, 378/496 và 397/460 ca trượt mới của B1 sẽ có ảnh đúng trở lại. Nhưng số ảnh đúng trung bình trong top K giảm từ 75,76 xuống 69,60 và từ 140,60 xuống 120,88. Lỗi mới lặp trên bản vẽ khác của cùng vật thể khoảng 10,5%, cao hơn đối chứng cùng lớp khác vật thể.
- [Bỏ lần lượt từng từ trong 601 từ](results/single-word-fragility/README.md) giữ nguyên B1 và bỏ cùng một đóng góp khỏi mọi photo. Ở phương pháp cục bộ, có thể cứu 551/1.151 và 461/726 ca trượt. Trong số này 494 và 384 ca chỉ có duy nhất một từ giúp đảo kết quả. Từ giải thích cho photo sai thứ K cứu được 505 và 411 ca nhưng cần nhãn. Nếu luôn bỏ từ mạnh nhất của sketch thì số trượt lại tăng 351 và 129. Đây là cận trên hậu kiểm và đối chứng, chưa phải cách sửa lỗi.
- [Đổi bằng chứng theo bố cục từng từ](results/word-layout-evidence/README.md) tăng chênh lệch điểm từ giữa photo đúng và sai lớp khoảng 23%. Khoảng 86% mức tăng là do độ lớn của vector truy vấn, một thừa số không thể đổi thứ tự trong số học chính xác.
- [Giảm điểm theo lượng thay đổi vùng ủng hộ từ](results/location-change-evidence/README.md) giảm số trượt pilot nhưng mAP giảm 0,77 / 0,99 điểm. Cả ứng viên đúng cũng cần thay đổi vị trí ủng hộ. Chưa có quy tắc đạt đồng thời ba mục tiêu về mAP, tìm ảnh mẫu và giảm trượt.

### Vì sao cùng một từ lúc cần giữ, lúc lại gây trượt?

[Dự báo từ qua các lần đảo hạng của 4.096 ảnh seen](results/word-competition-reference/README.md) không tốt hơn đối chứng tráo liên hệ giữa ảnh và điểm hình học. Trong 494 / 384 ca chỉ có duy nhất một từ giúp cứu truy vấn, có 481 / 366 ca mà chính từ đó lại cần giữ ở sketch khác. [Ghép hai vai trò theo cùng từ và cùng log odds trên sketch](results/word-role-trajectory/README.md) cho phép xem bằng chứng khác nhau ở đâu. Dùng cùng prompt sketch ở mọi ảnh, lấy logit của từ trừ trung bình 601 logit. Hiệu giữa nhóm cần giữ và nhóm gây trượt là 0,057 / 0,054 ở sketch được ghép, tăng lên 4,135 / 4,523 ở bản vẽ khác cùng nguồn và 8,403 / 10,929 ở photo khác cùng lớp. Ghép theo độ tin cậy làm giảm khác biệt đầu vào. Vai trò ban đầu dùng nhãn của gallery nên kết quả ở photo có thể phản ánh chính cách chọn nhóm.

Đặt D bằng chênh lệch hai vai trò trên photo khác cùng lớp trừ chênh lệch trên sketch khác vật thể cùng lớp. Khi phân rã embedding cuối, block 11 đóng góp 2,472 / 2,301 logit vào D. [Tắt thông điệp patch vào CLS và chạy lại phần còn lại](results/successive-patch-writes/README.md) cho kết quả phụ thuộc vào block 12.

![Khi chặn tín hiệu patch ở block 12, tác động của việc bật lại ở block 11 tăng từ 0,079 lên 2,149 logit trên Ext-1 và từ 0,122 lên 2,178 trên Ext-2](results/patch-write-compensation/transmission.png)

[Phân rã chính xác hiệu hai điều kiện](results/patch-write-compensation/README.md) cho thấy riêng hai mẫu số chuẩn hóa cuối đóng góp 0,699 / 1,013 logit. Sự thay đổi cách CLS đọc các patch cuối đóng góp 1,241 / 0,994. Dùng mọi lớp và 601 từ, phần attention này có tương quan giữa hai miền 0,820 / 0,811, cao hơn 0,780 / 0,761 của CLS gốc. Tuy vậy, [thay vector ảnh–ảnh bằng hướng thay đổi attention](results/conditional-patch-response/README.md) làm mAP kết hợp giảm 2,724 / 0,550 điểm trên pilot. Trung bình theo lớp che khuất độ biến thiên giữa các ảnh.

### Phân biệt ảnh hưởng của lớp và của từng sketch

[Kiểm tra lại các sự kiện thay đổi trạng thái trúng hoặc trượt sau khi bỏ một từ](results/withheld-word-context/README.md) phát hiện một yếu tố gây nhiễu. Với hai bản vẽ từ hai photo khác nhau nhưng cùng từ quyết định, hai vai trò trái dấu chỉ chiếm 0,185 / 0,597% cặp cùng lớp, so với 68,008 / 44,900% cặp khác lớp. Tỉ lệ này xét mọi từ làm đổi trạng thái, kể cả khi có nhiều từ. Trong phép nội suy theo từ và log odds ở nhóm chỉ một từ quyết định, mọi đối chứng trái vai trò có lớp khác với ca gốc.

Nếu đã biết lớp đúng và biết một từ có thể đảo kết quả, chỉ xét có photo đúng trong top K theo xác suất của từ đó cho độ chính xác cân bằng 95,15 / 96,58% khi đoán vai trò. **Đây là phép chẩn đoán dùng nhãn sau xếp hạng.** Cột xác suất của photo đã tham gia vào việc chọn sự kiện. Khi chỉ dùng 600 từ còn lại và mốc seen để xác nhận từ, độ chính xác cân bằng còn 48,94 / 45,59%. Ba trong 1.499 sự kiện ở Ext-2 đổi trạng thái khi chạy lại từ pixel sau khi bỏ từ, sát ngưỡng K. Vẫn giữ các sự kiện gốc.

[Chọn giữa hai từ bằng độ giống ảnh seen](results/visual-word-choice/README.md) không giảm tổng số trượt trên pilot. Trên toàn bộ sự kiện cũ, phép chọn này tăng trọng số cho 93,63 / 90,21% từ cần giữ nhưng cũng tăng cho 93,84 / 94,77% từ gây trượt. Tín hiệu thị giác xác nhận được một liên tưởng mạnh vẫn có thể dẫn đến ảnh sai lớp.

Trên 2.231 sketch chung giữa hai split, có 296 cặp sketch–từ mà bỏ từ làm đổi trạng thái trúng ở ít nhất một giao thức. Chỉ 36 cùng vai trò, 1 trái vai trò và 259 chỉ làm đổi trạng thái ở một giao thức. [Tách riêng việc thay gallery khỏi việc đổi K](results/withheld-word-context/README.md) cho thấy trong 103 trường hợp vẫn có tác động khi chấm lại ở K = 200 trên Ext-1, có 75 mất tác động khi chuyển gallery sang Ext-2 ở cùng K. Chỉ tiêu này phụ thuộc các ảnh gây nhầm có mặt trong gallery.

[Chỉ thay trọng số từ khi ảnh và text bất đồng](results/word-disagreement/README.md) giảm tổng số trượt từ 93 xuống 87 và tăng mAP pilot 0,050 / 0,231 điểm. Tuy nhiên trung bình mAP vẫn thấp hơn đối chứng tráo mốc. Khi loại liên hệ giữa từ và điểm thị giác bằng kỳ vọng trên mọi hoán vị, phần tăng thêm do thị giác còn +0,056 / −0,092 điểm. Trên Ext-2, thay đổi mẫu số AP@200 đóng góp −0,125 điểm vào mức tăng +0,231. Không đưa phương án này qua TU.

Một hệ quả đáng chú ý là phần thị giác riêng tăng chênh trung bình log bằng chứng trùng từ giữa photo đúng và sai khoảng 0,230 / 0,235. Khi xét riêng K ứng viên đúng và K ứng viên sai mạnh nhất ở thứ hạng ban đầu, con số chỉ còn 0,052 / 0,046. Hiệu ứng yếu đi ở cả 25 và 21 lớp. Tăng chênh lệch trung bình trên toàn gallery không đảm bảo loại được đối thủ mạnh ở đầu bảng.

### Khi đã biết từ đóng góp mạnh nhất, còn nhận ra được ảnh nguồn không?

[Ghép theo cùng từ và mức điểm](results/residual-word-evidence/README.md) chỉ có đủ đối thủ ở 162/800 sketch Ext-1. Không kết luận rằng phần từ còn lại giúp phân biệt lớp trên toàn bộ truy vấn. Tuy nhiên khi đổi chéo hai photo nguồn cùng lớp và giữ từ mạnh nhất ở cả bốn ô, có thể đo riêng hai tác động. Gỡ từ mà không chuẩn hóa làm giảm khả năng ghép đúng. Chuẩn hóa lại giúp ghép một đối một tăng 2,391 / 1,829 điểm phần trăm. Trừ mức trùng ngẫu nhiên giúp mỗi sketch tự chọn đúng tăng thêm 3,054 / 3,309 điểm, nhưng thay đổi tỷ lệ ghép một đối một chỉ +0,051 / −0,354. Trong điều kiện này, phần trùng ngẫu nhiên xếp hạng photo giống nhau cho cả hai sketch.

![Ảnh hưởng của từng bước lên hai cách chọn nguồn](results/residual-word-evidence/exchange.png)

[Phương pháp kiểm chứng từ](results/conditional-name-residual/README.md) thực hiện riêng cho mỗi từ w. Bỏ w, chuẩn hóa hai phân bố, lấy căn bậc hai và chiếu bỏ hướng hằng cùng hai hướng tương đồng với w do prompt sketch và photo tạo ra. Dùng tích vô hướng còn lại để kiểm chứng phần đóng góp của w. Tính kỳ vọng chính xác theo 601 khả năng từ trùng. Từng ảnh vẫn được mã hóa riêng.

Trên 9,70 / 7,65 triệu cặp ảnh nguồn và đối thủ cùng lớp, trong số cơ hội sửa đúng, chỉ 5,90% / 5,76% thật sự đảo được thứ tự. Nếu dùng riêng, tín hiệu kiểm chứng chọn đúng ảnh nguồn 61,38% / 58,61% trước mọi đối thủ cùng lớp. Trước 100 / 200 đối thủ cùng lớp mạnh nhất theo bản khóa, tỷ lệ giảm còn 43,46% / 46,10%. Đối thủ được chọn theo điểm gốc nên nhóm này chịu ảnh hưởng của quy tắc chọn.

Dùng sketch của một nguồn khác cùng lớp để chọn nhóm đối thủ đã tái hiện 86,43% / 81,97% mức giảm lợi thế của tín hiệu kiểm chứng so với Bhattacharyya đủ từ. Riêng tổng căn xác suất của photo, một cách xếp ảnh giống nhau cho mọi sketch, cũng thắng 68,89% / 61,46% trong nhóm mạnh nhất theo truy vấn đang xét. Điều này hạn chế diễn giải về khả năng giữ chi tiết vật thể từ một nhóm đối thủ được chọn có điều kiện.

[Đổi vai hai nguồn](results/conditional-name-residual/direction.md) kiểm tra riêng các cặp mà cả hai photo đều có bản vẽ. Giữ trọng số chọn cặp, cho từng bản vẽ chọn ảnh của mình và lấy trung bình hai chiều. Tín hiệu kiểm chứng từ chuyển từ kém Bhattacharyya đủ từ 17,730 / 7,089 điểm phần trăm sang hơn 2,540 / 3,236 điểm. Cách chọn chiều giải thích 94,92% / 90,77% mức giảm lợi thế khi chuyển từ mọi cặp sang đối thủ mạnh trên tập này. Đây là chênh lệch giữa hai tín hiệu ở một phép thử giới hạn. Không dùng nhiều sketch để suy luận.

### Phân bố từ giống nhau hơn có giúp tìm ảnh tốt hơn?

[Tách độ trải, khoảng cách hai từ đầu và hình dạng phần còn lại](results/name-concentration-origin/README.md) dùng A là độ giống của căn xác suất với hướng đều trên 601 từ. A cao khi phân bố trải đều. Với CLS gốc, A của sketch cao hơn photo nguồn trung bình 0,159 / 0,199. Dùng chung template ở cả hai phía vẫn có chênh lệch rõ. Với đầu đọc từ trong WG, chênh lệch tăng lên 0,566 / 0,596. Phần lớn thay đổi đến từ việc dùng căn xác suất ở sketch. Không thể gán hết cho thông tin cục bộ của patch.

![Tách ba phần đóng góp vào độ tập trung](results/name-concentration-origin/factors.png)

Trên toàn bộ hai split, giữ thứ tự từ, khoảng cách chuẩn hóa giữa hai từ đầu và hình dạng phần còn lại của WG. Chỉ thay độ lệch chuẩn logit của sketch từ giá trị CLS gốc sang giá trị WG. Cả 26.873 lượt truy vấn đều giảm độ lệch chuẩn. Phân bố sketch do đó trải đều hơn. Đầu bảng có thêm trung bình 2,684 / 2,211 photo đúng trong 200 vị trí đầu. Đóng góp của phần đầu vào AP toàn bảng tăng 0,603 / 0,681 điểm, phần còn lại giảm 0,481 / 0,922. Thay đổi mAP theo đúng giao thức là +0,121 [−0,370, 0,642] điểm ở Ext-1 và +1,713 [0,826, 2,554] điểm ở Ext-2. Đây là phân tích một thành phần cũ của WG, không cộng thêm vào điểm chính.

Trong 2.231 sketch có danh sách đường dẫn khớp nhau theo lớp ở hai split, mức chênh giữa hai hiệu ứng mAP là 1,776 điểm. Thay ngưỡng chấm đóng góp 1,766 điểm và thay gallery 0,010 điểm khi trung bình hai thứ tự đổi. Chỉ có bốn lớp chung. Không thể coi chênh lệch giữa mAP@all và mAP@200 là bằng chứng riêng về chuyển miền. [Bảng tổng precision và các đối chứng](results/name-concentration-origin/README.md#kiểm-tra-trên-toàn-bộ-hai-split)

### Từ phép chẩn đoán đến đầu đọc thị giác

Giữ đường CLIP gốc cho B1 và các từ. Tạo một bản CLS phụ sau block 11, chỉ bỏ thông điệp từ 49 patch tới CLS ở lần đọc này. Đưa bản CLS đó qua MLP 11 rồi dùng nó để đọc lại 49 patch gốc ở block 12. **Giữ toàn bộ thông điệp cuối** cho phép so ảnh–ảnh. Mỗi ảnh dùng một lần mã hóa, không thay pixel. So với cùng phép chiếu trên đầu đọc gốc, thay đổi này nâng mAP ảnh–ảnh trên phần ngoài pilot thêm 2,425 / 1,249 điểm. Khi kết hợp, mức tăng giảm mạnh.

[Giữ mọi key và value rồi thay riêng query](results/last-query-geometry/README.md) làm patch đứng đầu đổi ở khoảng 21% số head của sketch và 33% ở photo. Khoảng 81–83% bình phương thay đổi của logit đã trừ trung bình đến từ hướng trên 49 vị trí. Đây là phép đo tín hiệu bên trong, không thể diễn giải như phần trăm tăng mAP.

[Tách riêng thay đổi trên sketch, photo và mốc](results/query-domain-intervention/README.md) cho thấy phía photo đóng góp +2,822 / +1,262 điểm mAP ảnh–ảnh trên pilot. Khi thêm hệ số trùng từ, lợi ích biên của đầu đọc mới giảm 1,573 / 0,691 điểm trung bình trên các thứ tự thêm thành phần. [Thay luôn query ở nhánh từ của photo](results/photo-word-intervention/README.md) làm mAP kết hợp giảm 0,218 / 0,118 điểm. Vì thế cấu hình khóa chỉ can thiệp vào đường thị giác.

[Truy vết từng cặp photo đúng và sai](results/lexical-visual-crossings/README.md) phân biệt hai lý do lợi ích giảm. Trong nhóm cặp mà hình học mới sửa được, 67,02% / 64,83% đã được hình học cũ nhân độ trùng từ xếp đúng và vẫn đúng sau khi thay. Chỉ 14,85% / 17,17% trở thành cùng sai ở cả hai đầu sau khi nhân. Phép đếm này giải thích phần nào vì sao tăng điểm hình học riêng khó chuyển thành tăng điểm kết hợp. Xác suất đúng trên một cặp và mAP có trọng số thứ hạng khác nhau.

### Có cần thay đổi CLS riêng cho từng ảnh?

[Tách dịch chuyển chung và thay đổi riêng](results/last-query-specificity/README.md) cho thấy nếu chỉ cộng cùng độ lệch trung bình đo trên mốc seen, mAP ảnh–ảnh thay đổi −0,211 / +0,208 điểm. [Giữ góc nhưng đổi hướng](results/centered-query-controls/README.md) làm mất khoảng 0,57 điểm. Góc ở đây đo giữa hai query 768 chiều sau khi trừ tâm seen của từng điều kiện. Khi chặn thông điệp trước, sketch đổi khoảng 38°, photo khoảng 54°. Đích đến là trạng thái khác của chính ảnh đầu vào.

![So sánh CLS từng ảnh và query cố định theo độ sâu](results/query-depth-timing/timing.png)

[Thay thời điểm đọc CLS](results/query-depth-timing/README.md) trong khi giữ nguyên mọi key và value cho một đối chứng mạnh. Ngay cả CLS đầu vào, hằng số theo ảnh, cũng cho mAP 69,069 / 67,811 so với 65,682 / 65,822 khi dùng query cuối. Key ở từng vị trí vẫn thay đổi theo ảnh. [Đối chứng đổi chỗ các trọng số](results/initial-query-controls/README.md) giữ tổng và entropy nhưng giảm mAP tới 51,417 / 45,786 điểm.

[Tách logit trung bình theo 12 head và phần riêng](results/head-map-sharing/README.md) cho thấy khi chỉ softmax trên patch, phần chung đóng góp +2,525 / +2,044 điểm vào chênh lệch giữa query gốc và query cố định. Phần riêng đóng góp +0,359 / +0,331. Những thay đổi này bao gồm tác động chuẩn hóa theo photo seen. Đây là phép thử mAP ảnh–ảnh trên 800 / 672 sketch với đầy đủ gallery. Không dùng các số này để giải thích trực tiếp điểm kết hợp với B1.

### Từ CLS đầu vào tới bộ lọc dùng chung

Tính trước query từ CLS đầu vào, nhân với ma trận tạo key của block cuối để có 12 bộ lọc. Đặt mỗi bộ lọc lên đúng 49 patch gốc sau block 11, softmax trong từng ảnh rồi tổng hợp các value tương ứng. Cách đọc này thay riêng cosine ảnh–ảnh trong điểm kết hợp. [Bốn cấu hình trên toàn bộ Sketchy](results/static-patch-read/README.md) tách hai thay đổi. Dùng query cố định đóng góp +3,378 / +2,313 mAP ảnh–ảnh. Bỏ cạnh tự chú ý của CLS đóng góp +0,894 / +0,602. Khi kết hợp với B1, tổng hai mức tăng còn +0,635 / +0,401 điểm.

Hai cách giải thích cần kiểm tra. [Giữ tập trọng số và thay thứ tự patch](results/static-patch-order/README.md) cho thấy mức tập trung của phân bố cũng đóng góp vào mAP. [Dịch toàn bộ key](results/key-origin-controls/README.md) đảo dấu tương quan giữa độ dài key và điểm chọn vị trí mà không đổi attention. Do đó tương quan âm ban đầu chưa đủ để giải thích tại sao CLIP chọn một patch.

[Bỏ mốc và dùng độ trùng từ CLS gốc](results/reference-free-read/README.md) cho 76,069 / 72,426 trên toàn bộ Sketchy. [Đo đủ 16 tổ hợp trên pilot](results/static-score-attribution/README.md) cho thấy thay bằng chứng từ đóng góp +0,990 / +1,781 điểm. Riêng chuẩn hóa thị giác bằng mốc đóng góp +0,353 / +0,562 điểm với hai khoảng 95% chứa 0.

Khi [giữ bằng chứng từ cục bộ và bỏ mọi mốc](results/local-without-anchors/README.md), trung bình hai split đạt 75,617 nhưng điểm từng split là 76,755 / 74,479. Ext-2 không đạt điều kiện chuyển bộ. [Kiểm tra tính ổn định số học](results/lexical-numerics/README.md) cho thấy cả 29.003 sketch đều giữ đủ 601 xác suất dương và cùng từ đứng đầu khi chuyển phép tính sang log.

### Tách đóng góp của cơ chế đã có trong tài liệu

[Mục 5.2 của Is CLIP Cross-Eyed?](https://arxiv.org/html/2604.05971v1) đã bỏ cạnh tự chú ý của CLS rồi phân bổ lại toàn bộ trọng số cho các patch (AR). [Chạy cùng phép can thiệp trên toàn bộ Sketchy](results/cls-redistribution-control/README.md) cho thấy AR tăng riêng 17,924 / 19,846 điểm khi truy hồi ảnh–ảnh bằng CLS cuối. Sau AR, đổi riêng query sang hằng số từ CLS đầu vào tăng thêm 11,101 / 7,023 điểm. Với đầu ra chỉ chứa thông điệp patch, đổi query sau AR tăng 5,420 / 2,539 điểm. Các số này đo cosine trực tiếp, không dùng mốc hay text.

[Tách hai phần của AR](results/redistribution-paths/README.md) cho thấy bỏ riêng thông điệp CLS gửi cho chính nó, không tăng trọng số patch, khiến hai tâm miền xa hơn trên cả hai split. mAP ảnh–ảnh pilot vẫn tăng 11,919 / 12,596 điểm. Khi [đưa CLS mới sang đường từ](results/redistribution-text-transfer/README.md), mAP của B1 nhân đồng thuận từ thay đổi +0,399 / −3,365 điểm so với dùng CLS gốc ở pilot. Không thể suy ra hiệu quả của đường từ chỉ từ thay đổi trên cosine ảnh–ảnh.

[Thay riêng từ đầu, thứ tự phần còn lại và dãy xác suất trên mỗi phía](results/word-order-transfer/README.md) cho thấy ngay cả khi giữ thứ tự 601 từ gốc, riêng dãy xác suất mới làm mAP của W giảm 2,184 điểm trên pilot Ext-2. Đổi thứ tự nhưng giữ dãy xác suất gốc làm mất 3,009 điểm. Dùng [đối chứng phục hồi entropy](https://arxiv.org/html/2608.05945v1) vẫn kém mốc gốc 2,844 điểm. Can thiệp chỉ nằm ở nhánh thị giác trong bản khóa.

### Bản đồ cuối phản ánh nét vẽ hay ưu tiên vị trí chung?

[So với từng ảnh mẫu trên toàn bộ Sketchy](results/paired-patch-support/README.md), tương quan giữa tương phản cục bộ của sketch và logit photo tăng 0,048 / 0,066 khi đổi query. Tuy vậy tương quan với ảnh khác cùng lớp tăng 0,070 / 0,081. Khi so logit ở cả hai ảnh, khả năng phân biệt nguồn lại tăng. Phải đo cả độ khớp với ảnh nguồn và phần tăng ở các ảnh cạnh tranh.

![Đóng góp của ưu tiên vị trí theo bán kính vào mAP ảnh–ảnh](results/spatial-prior-test/radius.png)

[Tách trọng số theo 10 bán kính](results/static-spatial-bias/README.md) cho phép thay phần phân bổ giữa các bán kính, hoặc thay tỷ lệ tại các vị trí cùng bán kính. Với [đối chứng cố định từ 4.096 photo seen](results/spatial-prior-test/README.md), phần ưu tiên chung theo bán kính đóng góp +1,366 / +1,691 điểm trong mức tăng +2,884 / +2,375 mAP ảnh–ảnh trên pilot. Mức này tương ứng khoảng 47% / 71% chênh lệch khi thay query và giữ softmax trên 49 patch. Đầu đọc chính không cộng bản đồ tọa độ này.

[Đo độ lệch và độ trải trong các bản vẽ của cùng vật thể](results/sketch-centering/README.md) không tìm thấy xu hướng giảm lợi ích ổn định khi nét vẽ lệch tâm. Độ trải tăng một đơn vị patch liên hệ với mức giảm 1,024 / 1,791 điểm trong lợi ích AP ảnh–ảnh. Phép đo này vẫn thay đồng thời cả hai miền và cách tính mốc, chỉ cho thấy mối liên hệ.

[Chỉ can thiệp trên sketch](results/sketch-only-spatial/README.md), giữ nguyên photo, mốc và hai đường text, cho thấy ưu tiên bán kính chung đóng góp +0,983 / +1,313 điểm mAP ảnh–ảnh. Tuy nhiên độ dốc âm theo độ trải chủ yếu nằm ở phần dư sau khi tách bản đồ chung, −0,792 / −1,166 điểm AP mỗi đơn vị patch. Mức tăng trung bình và sự khác nhau giữa các bản vẽ của cùng vật thể có thể đến từ hai phần khác nhau.

### Khi photo gần hình ảnh điển hình của một từ

[Thử trừ ưu tiên photo theo từ](results/conditional-photo-offset/README.md) ước lượng riêng từng tâm thị giác từ 4.096 mốc seen và đo sai số giữa hai nửa mốc. Dùng hai chỉ số mốc khác nhau hạ độ lệch tuyệt đối trung bình từ 0,0654 xuống 0,0162. Tỷ lệ thắng ảnh cùng lớp tăng 0,809 / 0,448 điểm phần trăm trên pilot, nhưng mAP thay đổi +0,251 / −0,423. Phép kiểm tra dựa vào photo seen chưa đủ để quyết định hiệu chỉnh cho sketch unseen. Cả hai thử nghiệm dừng ở pilot.

### Độ tập trung của phân bố từ có thể làm sai thứ hạng

[Tách tích vô hướng thành hai thừa số](results/lexical-order-ceiling/README.md) cho thấy ngay cả khi bỏ thông tin về tên từ, tích hai dãy xác suất đã sắp thứ tự vẫn làm thay đổi thứ hạng. Bỏ thừa số đó khỏi cấu hình bộ lọc cố định giảm 146 / 111 lượt trượt trong cửa sổ precision. mAP thay đổi +0,292 / −1,320 điểm. Một can thiệp giảm lỗi nặng có thể làm thứ hạng của số đông kém đi.

### Photo nào được nhiều sketch khác nguồn chọn?

[Đo mức trùng của 10 photo đứng đầu trong mỗi lớp](results/photo-preference-depth/README.md) trên 8,03 / 7,69 triệu cặp có thứ tự loại ảnh hưởng của việc một ảnh được vẽ lại nhiều lần trong cùng cặp. Chỉ số R đã trừ mức ngẫu nhiên, bằng 1 khi hai danh sách trùng hoàn toàn và không hòa. Cosine CLS gốc và điểm trùng từ W đều thường xuyên đưa một số photo lên đầu, với R tự lặp 0,469 / 0,502 và 0,464 / 0,399. Nhưng R chéo giữa hai nhánh chỉ là **0,015 / 0,005**. Cùng có xu hướng chọn lặp không đồng nghĩa với việc cùng chọn một nhóm photo.

![Tách mức trùng ảnh qua độ sâu khỏi độ tập trung của tên từ](results/photo-preference-depth/depth.png)

Khi đọc cả hai phía bằng cosine sau mỗi attention và MLP, mức trùng với kết quả WG đã khóa đạt bền vững nửa giá trị cuối từ attention 7. Chênh lệch độ tập trung từ giữa nhóm photo mà WG chọn và các photo cùng lớp chỉ đạt mốc đó tại attention 12. Đây là hai mốc mô tả sau khi quan sát dữ liệu. Đầu đọc cuối được giữ cố định và có thể không phù hợp với các lớp sớm.

[Đổi đường truyền trong block 12](results/photo-preference-depth/paths.md) cho thấy khoảng 90% / 89% mức giảm A của nhóm photo này ở CLS gốc nằm ở đường trực tiếp của thông điệp patch. Khi chỉ mở lại đường trực tiếp và đường qua MLP cho phân bố từ của photo, giữ nguyên phần còn lại của WG, mAP tăng **3,785 / 2,816** điểm. Mức lặp R giữa các sketch giảm **0,122 / 0,100** dù xác suất từ trên nhóm photo đó tập trung hơn. Nguồn trong top 10 toàn gallery tăng từ 287 / 400 lên 417 / 494 lượt. Tỷ lệ thắng trong lớp thay đổi +1,615 / −0,643 điểm phần trăm, hai khoảng 95% chứa 0. Đây là chênh lệch so với việc chặn hai đường trong đúng đầu đọc đó, không cộng thêm vào mức tăng so với B1.

Hai phép thử tiếp theo giữ thứ tự cuối của 601 từ. [Gán dãy xác suất chung từ photo seen](results/reference-rank-spectrum/README.md) làm tỷ lệ thắng trong lớp tăng 1,413 / 0,472 điểm phần trăm nhưng mAP giảm 1,066 / 0,859 điểm trên pilot. [Chuyển phân bố số từ được ủng hộ qua thông điệp cuối](results/prefix-mass-transport/README.md) phục hồi phần lớn mAP đã mất nhưng gần như hòa với đối chứng chuyển trực tiếp theo thứ hạng và làm giảm tỷ lệ thắng so với WG. Cả hai dừng tại pilot. Bằng chứng mạnh hơn hiện nằm ở sự khác nhau giữa thứ tự tên từ và dãy xác suất.

### Vùng nào làm photo đổi quyết định giữa hai từ?

[Chặn thông điệp từng patch trong block cuối](results/sketched-word-switch/README.md) cho thấy nếu bỏ cả 49 thông điệp khỏi CLS cuối, từ đứng đầu của CLIP gốc thay đổi ở 8.786 / 7.010 photo. Trong nhóm đổi từ có bản vẽ, chặn riêng một patch có thể làm từ cũ vượt lại từ mới ở 12,23% / 13,93% số sketch khi xét có ít nhất một vị trí như vậy. Bản đồ thay đổi biên logit khớp bản vẽ thật hơn bản vẽ khác nguồn cùng lớp. Khi xét hai bản vẽ của cùng một photo, mức khớp này chỉ dự đoán đúng chiều thay đổi biên của sketch ở 51,51% / 50,76% số cặp. Hai khoảng 95% chứa 50%.

[Giữ nguyên toàn bộ logit ở cả hai đầu](results/sketched-word-switch/plane.md) và quan hệ giữa các đóng góp patch, một phép xoay phần bù vẫn đảo được dấu lợi thế khớp bản vẽ. Phần ngoài mặt phẳng hai đầu ra đóng góp khoảng 74% lợi thế ban đầu sau khi trừ độ lớn. [Phép chiếu theo vị trí](results/sketched-word-switch/spatial.md) cho thấy riêng ba bản đồ tạo được từ photo trước khi tra từ điển giữ 76,8% / 79,9% của lợi thế ngoài mặt phẳng. Hệ số kết hợp ba bản đồ vẫn phụ thuộc cặp từ. Khi tách thành phần này, tỷ lệ ghép đúng cặp từ với photo giảm từ 56,17% / 56,55% xuống 51,75% / 51,04%. Cho mỗi lớp trọng số bằng nhau, tỷ lệ còn 53,62% / 53,92%. Không thể khẳng định phần dư mất mọi thông tin về từ.

![Phân biệt khớp vùng và nhận ra cặp từ](results/sketched-word-switch/specificity.png)


### Biết vùng nào ủng hộ một từ có giúp truy hồi?

[Phép thử từ và vị trí](results/word-spatial-agreement/README.md) dùng ba bản đồ của từng photo để tạo một hướng cho mỗi danh từ. So hướng này với bố cục nét vẽ bằng xác suất trùng dấu trên siêu phẳng ngẫu nhiên. Trên toàn bộ Sketchy, khi đòi hỏi cả trùng từ và trùng dấu, số lượt tìm được ảnh nguồn ở top 10 tăng từ 417 / 494 lên **730 / 678**. Tuy nhiên mAP giảm 0,210 / 0,016 điểm so với bộ lọc cố định.

[Chia thành bốn đối chứng](results/word-spatial-agreement/condition.md) cho thấy **87,25% / 88,22%** phần tăng tỷ lệ thắng ảnh cùng lớp vẫn quy được cho bố cục chung theo cách tính trung bình hai thứ tự can thiệp. Khi chỉ cập nhật xác suất từ phía photo có điều kiện theo vị trí, mAP đạt **77,021 / 75,512**. Trung bình hai split hơn bộ lọc cố định 0,036 điểm và kém bản kiểm chứng bằng các từ còn lại 0,020 điểm. Dừng trước TU theo tiêu chí đã đặt.

[Đổi phía cập nhật](results/word-spatial-agreement/side.md) trong pilot cho thấy cùng bằng chứng làm thay đổi xác suất trùng từ nhiều hơn khoảng 8,6 / 8,8 lần khi cập nhật sketch. Đây là tỷ số của hai trung bình trị tuyệt đối trên các cặp thật. Đổi phía tăng tỷ lệ thắng trong lớp 2,539 / 2,747 điểm phần trăm, đồng thời làm mAP giảm 0,516 / 0,211 điểm. Cần kiểm tra lại khi dùng chung đầu đọc và prompt trước khi quy sự chênh lệch này cho bản chất hai miền.

### Đâu là chênh lệch do ảnh và đâu là chênh lệch do đầu đọc?

[Đổi chéo hai đầu đọc trên cùng ảnh](results/spatial-evidence-crossover/README.md) phân rã mức thay đổi của phân bố từ khi bổ sung một dấu không gian. Hai quy tắc đọc khác nhau giải thích 67,1% / 62,7% chênh lệch độ phân tán Gini và 89,5% / 81,0% chênh lệch về khối lượng xác suất di chuyển, theo trung bình hai thứ tự đổi. Phần lớn ảnh hưởng của đầu đọc đến từ việc kết hợp với prior. Dùng cùng prompt photo và cosine CLS gốc, độ phân tán ở sketch vẫn cao hơn 22,974 / 28,552 điểm.

[Giữ thứ tự tên, đổi dãy xác suất](results/spatial-evidence-crossover/rank.md) cho thấy trong phép kiểm tra vị trí, thay dãy xác suất giải thích 9,809 / 9,827 điểm phần trăm trong tổng mức tăng 11,276 / 12,329 khi chuyển từ phân bố sketch sang phân bố photo. Chỉ xét hạng của ảnh mẫu so với 99 nguồn khác cùng lớp. Tách hai yếu tố làm thay đổi cách diễn giải mức tăng do “khớp từ”.

![Đổi thứ tự, xác suất và cách tính bằng chứng vị trí](results/conditional-spatial-axis/spatial-controls.png)

[Bỏ hướng từ, giữ không gian ba chiều của photo](results/spatial-evidence-crossover/parts.md) đạt 70,661% / 69,706% thắng trên cùng 99 đối thủ. Đảo vai chỉ đạt 57,656% / 58,574%. Tách bố cục quanh tâm giảm mạnh phần ưu tiên chung, giữ gần nguyên tỷ lệ thắng. Trong top 10 toàn gallery, phép chiếu trúng nguồn 253 / 234 lần, còn đối chứng dùng quan hệ trước block 1 trên sketch và sau block 8 trên photo trúng 676 / 769 lần.

[So hướng từ với hai hướng vuông góc](results/conditional-spatial-axis/README.md) làm mAP pilot giảm trung bình 0,139 điểm. 57 trong 63 lượt mới trúng nguồn cũng có ở đối chứng thưởng chung cho mọi từ. [Giữ nguyên tổng xác suất](results/conditional-spatial-axis/vote.md) khôi phục phần lớn mAP nhưng mất lợi thế top 10. Cả hai dừng ở pilot. [Đối chứng tích phân](results/conditional-spatial-axis/null.md) tái tạo gần đúng hiệu ứng khi tráo mọi tên bằng hai mômen từ điển và điểm gốc do photo xác định. Tái tạo tốt hơn ma trận hướng vẫn thua phép đo thuần thị giác khi so 99 ảnh nguồn. Chưa có bằng chứng gắn nhãn từ cho các trục này cải thiện mAP.

### Vì sao một tín hiệu đúng trên từng cặp ảnh lại làm giảm mAP?

[Phép xoay giữ nguyên đầu ra trước và sau khi CLS đọc patch](results/endpoint-rotation-average/README.md) kiểm tra thông tin hướng còn sót lại khi đã giữ nguyên mọi điểm từ toàn ảnh. Dùng kỳ vọng giải tích trên 510 chiều vuông góc, không cần sinh ảnh hay lấy trung bình nhiều lượt suy luận. Phần vượt kỳ vọng cải thiện xác suất ảnh nguồn thắng một photo cùng lớp 0,650 / 1,301 điểm phần trăm trên pilot, trong khi mAP giảm 0,057 / 0,093 điểm.

![Khi cố định photo và thay từng phần của sketch](results/endpoint-rotation-average/channel-exchange.png)

[Thay một phần của sketch sau khi chấm](results/endpoint-rotation-average/donors.md) giữ nguyên photo, lần lượt dùng một bản vẽ lại, một bản khác nguồn cùng lớp, hoặc một bản khác lớp. Từ vẽ lại sang khác nguồn cùng lớp, tỷ lệ phân biệt được cặp thật tăng khoảng 18,58 / 18,49 điểm phần trăm khi thay tương phản không gian và chỉ 0,625 / 1,031 khi thay phân bố từ. Từ khác nguồn cùng lớp sang khác lớp, tỷ lệ tăng 1,867 / 0,963 với tương phản và 10,229 / 11,540 với từ. [Đổi chéo cả hai yếu tố](results/endpoint-rotation-average/pairs.md) chưa cung cấp đủ bằng chứng rằng cần đúng phân bố từ của từng bản vẽ để khớp đúng từng vật thể.

[Giữ cùng các cặp nguồn ở cả hai chiều](results/conditional-noun-concentration/reciprocal.md) giải thích thêm một giới hạn. Khi hai ảnh đã trùng một tên, xác suất lặp lại chính tên đó phân biệt cặp thật với cặp sai khác lớp tốt hơn 18,834 / 19,577 điểm phần trăm nếu giữ photo thay vì giữ sketch. Trừ độ tập trung tên riêng của photo thu hẹp khoảng cách xuống 3,122 / 4,907 điểm. Phép trừ này giữ nguyên từng quyết định ghép hai nguồn với hai bản vẽ. Tỷ lệ ghép đúng trong lớp vẫn chỉ 48,298% / 47,138%.

[Kiểm tra trên toàn gallery](results/conditional-noun-concentration/README.md) và hai pilot [giữ khối lượng xác suất](results/conditional-noun-concentration/retained.md), [dùng thay đổi độ tập trung](results/conditional-noun-concentration/change.md) đều chưa cho ứng viên tốt hơn. Cách cuối giúp thắng thêm trung bình 0,281 / 0,182 lượt trước hai photo sai sát điểm. [Tách AP theo từng hạng](results/conditional-noun-concentration/prefix.md) cho thấy Ext-1 được 0,088 điểm ở 100 hạng đầu và mất 0,364 sau đó. Trên Ext-2, mẫu số thay đổi theo số ảnh đúng trong top 200, bù đủ phần mất ở tử số để mAP nhích 0,045 điểm. Các can thiệp này chỉ dùng Sketchy.

## 5. Đánh giá tính mới và giới hạn công bố

| Tiền lệ | Điều cần phân biệt ở đây |
|---|---|
| [FREEDOM](https://arxiv.org/abs/2412.03297) dùng từ rời rạc cho chuyển miền | Chuyển truy vấn qua từ là nền tảng có sẵn. Thí nghiệm dùng từ điển nhỏ cố định và đo chính xác các trường hợp đổi thứ hạng. |
| [STRAD](https://arxiv.org/pdf/1911.13251) và [MA-SBIR](https://arxiv.org/pdf/2401.04860) học cách xử lý bất đối xứng miền hoặc tách biểu diễn miền và nội dung | Đọc CLIP đóng băng ở hai độ sâu, đảo vai trò và thay riêng phép chia trong LayerNorm để kiểm tra nguyên nhân. |
| [SENet](https://openaccess.thecvf.com/content/CVPR2023/html/Lee_Revisiting_Self-Similarity_Structural_Embedding_for_Image_Retrieval_CVPR_2023_paper.html) và [Splice](https://arxiv.org/pdf/2311.12193) dùng tự tương đồng nội ảnh | Tự tương đồng đã có tiền lệ. Phần đáng kiểm tra là sự hình thành quan hệ từ hệ số chuẩn hóa và tính bất đối xứng giữa hai miền. |
| [Sketch2Inspire](https://arxiv.org/html/2608.29364v1) phân biệt độ phù hợp theo lớp và cấu trúc | Sự khác biệt giữa hai tiêu chí đã được mô tả. Tại đây phép đo giữ nguyên thứ tự ứng viên và tách chính xác ảnh hưởng của việc dời một ảnh mẫu tới AP. |
| [I-JEPA](https://openaccess.thecvf.com/content/CVPR2023/papers/Assran_Self-Supervised_Learning_From_Images_With_a_Joint-Embedding_Predictive_Architecture_CVPR_2023_paper.pdf) học predictor biểu diễn đích | Các phép phản chiếu và các đầu đọc trên không huấn luyện predictor. Đối chiếu JEPA chủ yếu ở [kiểm tra dự đoán tín hiệu bị giữ lại](results/held-head-prediction/README.md). |
| [Hydra Effect](https://arxiv.org/abs/2307.15771) và [Explorations of Self-Repair](https://proceedings.mlr.press/v235/rushing24a.html) đo bù trừ trong mô hình ngôn ngữ | Ở đây dùng hai thông điệp từ patch tới CLS, tách riêng chuẩn hóa L2 và LayerNorm, rồi kiểm tra hiệu ứng trên truy vấn cùng mức xác suất nhưng tác động thứ hạng trái dấu. |
| [CaiT](https://arxiv.org/pdf/2103.17239) và [Scaling Vision Transformers](https://arxiv.org/pdf/2106.04560) nghiên cứu cách gom thông tin từ patch vào một vector | Dùng query cố định đã có tiền lệ. Phần kiểm chứng ở đây giữ nguyên bảng patch của CLIP, lần lượt đưa vào 23 trạng thái CLS và thay chéo bản đồ chung, riêng giữa các head. |
| [Is CLIP Cross-Eyed?](https://arxiv.org/html/2604.05971v1) phân tích ưu tiên vùng trung tâm và đã đề xuất triệt cạnh tự chú ý của CLS | Softmax trên patch đã có tiền lệ trực tiếp ở mục 5.2. Câu hỏi riêng ở đây là thay query khi đã giữ softmax trên patch tác động thế nào lên khả năng phân biệt lớp và vị trí của vật thể. |
| [DisAmb](https://openaccess.thecvf.com/content/CVPR2026/papers/Zhou_Modeling_the_Visual_Ambiguity_of_Human_Sketches_CVPR_2026_paper.pdf) kiểm tra sự mơ hồ do nền và vật thể đồng xuất hiện, dùng nhãn và mặt nạ để huấn luyện | Đối chiếu bản vẽ chung nguồn kiểm soát photo và lớp. Hệ số chuẩn hóa của patch không cần nhãn để tính, nhưng cũng chưa được xác nhận là mặt nạ vật thể. |
| [When Lines Meet Textures](https://openaccess.thecvf.com/content/CVPR2026/papers/Zhu_When_Lines_Meet_Textures_Spatial-Frequency_Aligned_Diffusion_Features_for_Cross-Sparsity_CVPR_2026_paper.pdf) khảo sát chênh lệch tần số và căn chỉnh đặc trưng khuếch tán | Phép đo trên CLIP bám theo một tương phản của từng ảnh và dùng vị trí tráo làm đối chứng. Chưa tách được đầy đủ ảnh hưởng của phổ không gian khỏi nội dung. |
| [Phân tích ma trận query và key](https://arxiv.org/abs/2405.14880) và [hình học của các hướng chuẩn hóa](https://arxiv.org/pdf/1512.02863) đã cung cấp công cụ phân tích phổ | Kiểm tra lần lượt hướng đẳng hướng, hướng của photo seen và hướng thật của từng ảnh trên cùng bảng patch rồi nối kết với thay đổi AP. |

[Selective Match Kernels](https://avrithis.net/data/pub/pdf/journ/J25.ijcv15.asmk.pdf) đã so các phần dư khi trùng từ thị giác. [DKD](https://arxiv.org/pdf/2203.08679) đã tách xác suất ngoài lớp đích trong huấn luyện. Ở đây mỗi từ công khai được kiểm chứng bằng phần còn lại của cùng từ điển, sau khi chiếu bỏ các hướng liên quan đến chính từ đó. Điểm đáng chú ý là khả năng phân biệt lợi ích do ghép đúng với lợi ích do bớt chọn cùng một photo. Chưa có bằng chứng đủ mạnh về tính mới của toàn hệ thống.

Bằng chứng mạnh nhất là chuỗi phép thử về độ sâu và LayerNorm trên cùng CLIP, cùng gallery và các đối chứng đảo chiều. Chưa chứng minh rằng mô hình đã học hình dạng thuần túy, rằng kết quả giữ được khi vẽ từ trí nhớ, hay rằng cơ chế riêng giải thích mức tăng lớn theo lớp. Không có cơ sở để gắn nhãn SOTA hoặc công bố A* từ bảng này.

## 6. Phạm vi kiểm định

Cùng OpenAI CLIP ViT-B/32 đóng băng, không gradient, không huấn luyện, không nhiều góc nhìn, không chọn từ theo danh sách lớp test. Mỗi ảnh có thể mã hóa độc lập. Các thống kê tập test, lớp và ID nguồn phục vụ phân tích sau khi tính điểm, chọn mẫu pilot hoặc chấm bài. Không bỏ hay gộp photo. Gallery có 17.100 / 12.552 / 27.262 dòng, bao gồm 12 / 47 / 400 dòng trùng byte sau lần đầu. Một ảnh mốc seen trùng byte với một ảnh đánh giá, vẫn được giữ nguyên theo giao thức. Đây là giới hạn khi diễn giải độc lập ở cấp tệp.

[Đối chiếu từ điển sau khi khóa](results/static-patch-read/vocabulary.csv) cho thấy tên 18/25, 14/21 và 15/30 lớp xuất hiện nguyên dạng khi đổi gạch dưới thành khoảng trắng và chuyển thành chữ thường. Trên nhóm khác tên, bản bộ lọc cố định hơn B1 mạnh 9,234 / 6,913 / 4,478 điểm. Những từ gần nghĩa vẫn có thể mang thông tin lớp.

Cần một kiểm định độc lập sau khóa, với từng nguồn dữ liệu được phê duyệt. Mọi phân tích trên Sketchy ở đây là thăm dò. Không dùng TU để chọn phương pháp. Các nhánh chưa qua điều kiện hai split không được chấm TU. Khoảng 95% trong các báo cáo chi tiết lấy mẫu lại theo lớp, hoặc theo từ khi so các trường hợp cùng từ. Chưa hiệu chỉnh cho lựa chọn và nhiều phép thử. Toàn bộ nhân quả được phát biểu trong phạm vi các can thiệp tính toán đã kiểm tra.
