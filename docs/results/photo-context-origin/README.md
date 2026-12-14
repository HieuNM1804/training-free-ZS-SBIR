# Tại sao photo cần nhiều block hơn sketch để khớp bố cục?

**Phát hiện chính.** Khi xử lý photo qua tám block, cùng một thông điệp attention vừa đi thẳng vào luồng residual vừa thay đổi đầu vào MLP. Nếu cắt riêng từng đường, kết quả tìm ảnh mẫu gần với việc cắt cả hai. Khi giữ đồng thời hai đường, xác suất ảnh mẫu thắng một photo khác cùng lớp tăng thêm khoảng 9 điểm phần trăm. Một phần lớn tác động đo ở đầu vào MLP vẫn xuất hiện khi cấp cho mọi patch một vector chung. Cần tách điều này khỏi tác động của việc truyền nội dung riêng giữa các vùng.

[Đầu đọc cấu trúc](../relation-origin/README.md) dùng cosine giữa hai vector quan hệ R. Mỗi ảnh có 49 patch, tạo 1.176 cặp. Loại ảnh hưởng cộng của từng vị trí và độ dời khỏi khoảng cách bình phương giữa các patch rồi chuẩn hóa L2. Chỉ dùng CLIP ViT-B/32 đóng băng. Cố định sketch sau ln_pre trước block 1, trừ thí nghiệm đối xứng ở phần cuối. Photo đi tới block 8 đã chọn từ nghiên cứu trước. Mỗi biến thể dùng mọi photo trong gallery. Các số cách nhau bằng dấu gạch chéo lần lượt là Ext-1 / Ext-2.

## 1. Trừ một vector ở đầu ra khác gì chặn nó từ đầu?

Cho x là trạng thái vào block. Gọi a = Attention(LN₁(x)) và F(z) = MLP(LN₂(z)). Đầu ra gốc là x + a + F(x+a). Nếu trừ tổng tám thông điệp a khỏi đầu ra cuối cùng, vẫn còn các F đã đọc a và mọi phép tính trung gian gốc. Nếu loại bỏ a ở từng block rồi tính lại những gì theo sau, mỗi patch chỉ còn phép biến đổi riêng x + F(x).

| Can thiệp phía photo | Trúng mẫu top 10 | Thắng photo khác cùng lớp (%) |
|---|---:|---:|
| Trước block 1 | 222 / 282 | 57,787 / 59,379 |
| Block 8 nguyên bản | 676 / 769 | 74,613 / 73,831 |
| Trừ tổng a sau block 8 | 583 / 638 | 72,158 / 71,482 |
| Trừ tổng F sau block 8 | 649 / 702 | 72,618 / 71,648 |
| Tắt attention ở mọi block | 366 / 382 | 65,083 / 64,725 |
| Chỉ cho từng patch chú ý chính nó | 249 / 296 | 58,954 / 59,739 |
| Bỏ CLS, giữ trao đổi giữa các patch | 549 / 593 | 73,347 / 72,789 |

Khoảng cách giữa trừ a ở cuối và tắt từ đầu là +7,075 [5,671, 8,574] / +6,758 [5,372, 8,160] điểm phần trăm thắng trong lớp. Cả 25 / 21 lớp đều dương. Trên đường gốc, cộng các thay đổi liên tiếp sau attention cho +2,294 / +2,385 điểm và sau MLP cho +14,531 / +12,066. Tổng bằng sự thay đổi từ block 0 đến 8. Cộng theo thứ tự này dễ dẫn đến kết luận sai rằng MLP tự xử lý từng patch là đủ.

[Thiết kế](../../../experiments/photo_context_origin/study.py) · [Ext-1](results/context-sketchy_1.json) · [Ext-2](results/context-sketchy_2.json)

## 2. Cắt tại một block duy nhất

Chạy lại từng block với x gốc, đo ngay ở đầu ra rồi bỏ kết quả can thiệp. Trong điều kiện song song, đầu ra là x + a + F(x). Trong điều kiện qua MLP là x + F(x+a). Hai đối chứng khác thay đầu vào F bằng x cộng giá trị chiếu của chính patch hoặc trung bình m của 49 thông điệp trong ảnh. Mọi đối chứng ở cột cuối giữ đường trực tiếp x + a.

| Block | Gốc | Song song | Qua MLP | Cắt cả hai | Giá trị bản thân | Trung bình m |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 269 / 336 | 337 / 403 | 227 / 292 | 289 / 361 | 226 / 279 | 352 / 449 |
| 2 | 308 / 377 | 324 / 396 | 323 / 382 | 340 / 389 | 340 / 410 | 323 / 391 |
| 3 | 421 / 443 | 254 / 281 | 393 / 425 | 266 / 288 | 333 / 384 | 406 / 431 |
| 4 | 476 / 530 | 388 / 399 | 467 / 502 | 399 / 419 | 405 / 426 | 483 / 534 |
| 5 | 598 / 662 | 477 / 524 | 603 / 649 | 432 / 516 | 496 / 527 | 528 / 581 |
| 6 | 690 / 750 | 575 / 651 | 683 / 745 | 513 / 596 | 586 / 646 | 628 / 705 |
| 7 | 697 / 755 | 640 / 678 | 703 / 745 | 563 / 615 | 698 / 736 | 693 / 736 |
| 8 | 676 / 769 | 652 / 706 | 683 / 757 | 621 / 662 | 665 / 727 | 679 / 770 |

Các ô là số truy vấn có ảnh mẫu trong top 10 toàn gallery. Block 3 có mức chênh lớn ở cả hai split. Ngược lại ở block 1 và 2, song song giúp trúng mẫu nhiều hơn. Cộng **tám so sánh riêng**, việc cho MLP đọc a khi vẫn giữ đường trực tiếp tăng xác suất thắng trong lớp 7,083 / 7,505 điểm. Chỉ dùng m tăng 5,503 / 4,978 điểm. Tổng này có thể đếm một sketch tám lần. Hiệu ứng của một can thiệp kéo dài tám block được đo riêng ở phần 4.

[Thiết kế](../../../experiments/photo_context_origin/relay.py) · [Ext-1](results/relay-sketchy_1.json) · [Ext-2](results/relay-sketchy_2.json)

## 3. Một vector chung có thể thay đổi khoảng cách giữa hai patch bằng cách nào?

R(X+m) = R(X) với cùng m cộng vào mọi vị trí. Phép trừ trung bình theo vị trí triệt tiêu m chính xác trong toán học. Thực nghiệm kiểm tra cả m và trung bình thay đổi đầu ra MLP khi cộng sau block. Sai số cực đại của vector quan hệ ở các lô kiểm tra dưới 3 × 10⁻⁸. Nếu m đi vào F trước khi tính quan hệ, đầu ra thay đổi khác nhau tùy patch.

Đặt uᵢ và v là xᵢ và m sau khi trừ trung bình theo kênh. Đặt sᵢ và tᵢ là nghịch đảo độ lệch chuẩn có epsilon của xᵢ và xᵢ+m. Tại đầu vào MLP, thay đổi từ γ ⊙ uᵢ sᵢ + β sang γ ⊙ (uᵢ+v)tᵢ + β. Đổi riêng tử và mẫu số, lấy trung bình hai thứ tự thay. Đối chứng thứ ba cộng đúng một vector γ ⊙ v meanᵢ(sᵢ) sau LayerNorm. Hai phép chiếu affine của MLP sẽ chỉ dịch mọi patch như nhau nếu bỏ hàm kích hoạt ở giữa. Do đó biến thiên theo vị trí ở đối chứng này phải đi qua QuickGELU. Không cần gradient.

| Tổng tám hiệu ứng riêng, điểm phần trăm thắng trong lớp | Ext-1, khoảng 95% | Ext-2, khoảng 95% |
|---|---:|---:|
| Trung bình của ảnh so với không cấp thông điệp | +5,503 [3,571, 7,364] | +4,978 [3,318, 6,883] |
| Trung bình cố định từ 4.096 photo seen so với không cấp | +4,846 [3,167, 6,429] | +4,696 [3,280, 6,259] |
| Trung bình của ảnh trừ trung bình cố định | +0,657 [0,252, 1,087] | +0,282 [−0,318, 0,878] |
| Đóng góp của tử số | +6,113 [3,573, 8,646] | +5,563 [3,257, 8,127] |
| Đóng góp của mẫu số | −0,610 [−1,427, 0,156] | −0,585 [−1,533, 0,239] |
| Vector chung sau LayerNorm so với không cấp | +5,197 [2,978, 7,406] | +4,762 [2,744, 7,083] |

Hai dòng tử và mẫu cộng thành dòng đầu. Các dòng còn lại là so sánh riêng. Đối chứng cố định vẫn giữ x và đường trực tiếp của ảnh. Kết quả này thu hẹp cách giải thích dựa trên trao đổi thông tin riêng của từng ảnh. [Trên sketch ở đầu vào](../depth-asymmetry-controls/README.md), mẫu số thay đổi theo vị trí có vai trò lớn. Ở photo sau các MLP, chỉ thay tử số chung hoặc thêm cùng một vector trước phi tuyến đã có tác động rõ.

[Thiết kế](../../../experiments/photo_context_origin/broadcast.py) · [Ext-1](results/broadcast-sketchy_1.json) · [Ext-2](results/broadcast-sketchy_2.json)

## 4. Khi trạng thái can thiệp đi vào block kế tiếp

Tại mỗi block, tính a từ trạng thái thực của từng nhánh. Patch trả về x + d + F(x+b). Cập nhật CLS theo công thức gốc trên trạng thái đó. Gọi c là vector cố định riêng từng block tính trên photo seen. Ký hiệu 0 nghĩa là không cấp thông điệp ở đường tương ứng.

| d | b | Trúng mẫu top 10 | Thắng trong lớp (%) |
|---|---|---:|---:|
| a | a | 676 / 769 | 74,613 / 73,831 |
| a | 0 | 380 / 425 | 64,346 / 63,735 |
| 0 | a | 364 / 412 | 65,489 / 65,357 |
| 0 | 0 | 366 / 382 | 65,083 / 64,725 |
| a | m | 530 / 591 | 72,513 / 70,775 |
| a | c | 510 / 505 | 72,606 / 70,835 |
| 0 | m | 388 / 432 | 65,995 / 65,648 |
| 0 | c | 333 / 371 | 65,158 / 64,829 |
| m | m | 405 / 456 | 67,359 / 66,560 |
| c | c | 315 / 367 | 64,868 / 64,470 |

![Trên cùng là các lần thay đầu vào MLP riêng từng block. Dưới cùng là bốn điều kiện áp dụng đồng thời ở tám block.](paths.png)

Với chỉ số Y, tương tác Y(a,a) − Y(a,0) − Y(0,a) + Y(0,0) là **+9,861 [7,918, 11,859] / +9,464 [7,244, 11,629]** điểm phần trăm thắng trong lớp. Biên cosine trung bình giữa mẫu và photo khác cùng lớp cũng có tương tác +0,05395 / +0,05143. Nguồn gốc không thể quy hoàn toàn cho phép xếp hạng. Tuy nhiên việc đặt a bằng 0 cũng loại dịch chuyển chung, làm thay đổi đầu vào của các block sau so với phân bố khi huấn luyện.

**Giả thuyết đặt trước chỉ đúng một phần.** Khi d = 0, thay c bằng m ở MLP tăng +0,837 / +0,819 điểm phần trăm thắng trong lớp. Khi d = a, thay đổi là −0,093 [−0,598, 0,372] / −0,060 [−0,615, 0,429]. Tỉ lệ trúng mẫu top 10 tăng +0,141 [−0,115, 0,401] / +0,677 [0,257, 1,241] điểm phần trăm. Chưa có bằng chứng m cần vượt c về mọi chỉ số. Từ (a,m) tới (a,a) còn tăng +2,100 / +3,056 điểm phần trăm thắng trong lớp.

[Thiết kế](../../../experiments/photo_context_origin/stack.py) · [Ext-1](results/stack-sketchy_1.json) · [Ext-2](results/stack-sketchy_2.json)

## 5. Cùng một phép thử trên hai miền

Khi thay a bằng 0, một phần ảnh hưởng có thể đến từ việc bỏ vector chung cho mọi vị trí. Để thử riêng tác động của **chênh lệch giữa các vị trí**, giữ trung bình m của chính thông điệp ở mỗi block. Dùng bốn tổ hợp của d và b trong {a, m}. Xét từng miền trong khi phía còn lại cố định, một lần ở đầu vào và một lần sau block 8 gốc. Gọi A là cả hai đường gốc, M là cả hai đường dùng m, 0 là biểu diễn trước transformer. Đây là phép so cùng ảnh, cùng checkpoint và lưới patch.

| Sketch × photo | Thắng trong lớp (%) | Trúng mẫu top 10 | mAP chỉ dùng quan hệ |
|---|---:|---:|---:|
| A × A | 71,713 / 70,526 | 470 / 528 | 5,058 / 12,429 |
| A × M | 60,132 / 59,945 | 208 / 258 | 4,763 / 10,456 |
| M × A | 71,771 / 71,103 | 623 / 681 | 4,948 / 12,787 |
| 0 × A | 74,613 / 73,831 | 676 / 769 | 4,959 / 13,003 |
| 0 × M | 67,359 / 66,560 | 405 / 456 | 4,805 / 11,852 |
| A × 0 | 48,255 / 50,829 | 99 / 126 | 4,463 / 9,257 |
| M × 0 | 49,836 / 51,884 | 173 / 224 | 4,438 / 10,078 |
| 0 × 0 | 57,787 / 59,379 | 222 / 282 | 4,504 / 10,692 |

**So sánh chính đặt trước.** Khi phía kia ở A, chuyển photo từ M lên A tăng xác suất thắng trong lớp +11,581 [9,905, 13,199] / +10,581 [8,619, 12,463] điểm phần trăm. Chuyển sketch từ M lên A cho −0,059 [−0,713, 0,569] / −0,577 [−1,326, 0,128]. Chênh lệch hai hiệu ứng là **+11,640 [9,842, 13,342] / +11,158 [8,839, 13,504]**, dương ở 25/25 và 21/21 lớp. Vì cả hai hiệu ứng có điểm cuối chung A × A, chênh lệch này đúng bằng Y(M × A) − Y(A × M). Khi phía kia ở 0, chênh lệch vẫn dương +8,836 / +8,326 điểm ở mọi lớp.

Khi phía kia ở A, tương tác của việc khôi phục a thay vì m trên hai đường truyền là +4,401 / +3,866 ở photo, +0,573 / +0,781 ở sketch. Chênh giữa hai miền là +3,828 [2,763, 4,837] / +3,085 [1,839, 4,335]. Khi phía kia ở 0, chênh của hai tương tác chỉ còn +0,417 / +0,264 và hai khoảng đều chứa 0. Giữ trung bình ảnh là một đối chứng quan trọng. Con số tương tác khoảng 9,5 ở phần 4 không thể được gán hết cho nội dung riêng của từng patch.

**Biên điểm, xác suất thắng và top 10 cũng có thể đi ngược nhau.** Khi khôi phục a ở sketch với photo ở A, biên cosine mẫu trừ trung bình cùng lớp tăng +0,01052 / +0,00770. Nhưng số lượt trúng mẫu giảm 153 / 153. Khi so hai miền, chênh lệch tác động lên mAP chỉ dùng cấu trúc là +0,185 [−0,130, 0,470] / +2,331 [−0,410, 4,803]. Kết quả mạnh nhất gắn với xếp hạng **trong lớp**. Đây là giới hạn căn bản đối với việc dùng bố cục làm đại diện cho ngữ nghĩa.

[Thiết kế và chấm 16 cặp](../../../experiments/photo_context_origin/domains.py) · [Đường truyền](../../../tf_sbir/spatial_attention_paths.py) · [Ext-1](results/domains-sketchy_1.json) · [Ext-2](results/domains-sketchy_2.json)

## Đối chiếu với tài liệu

- [PaLM, mục 2](https://arxiv.org/pdf/2204.02311) dùng nhánh attention và MLP song song khi xây dựng mô hình. Thay công thức trên một CLIP đã huấn luyện tuần tự tạo đầu vào lệch phân bố. Đối chứng này chỉ cho biết CLIP đang dùng tín hiệu nào.
- [Context Broadcasting, mục 3.2 và 4.1](https://openaccess.thecvf.com/content/ICCV2023/papers/Hyeon-Woo_Scratching_Visual_Transformers_Back_with_Uniform_Attention_ICCV_2023_paper.pdf) thêm trung bình token trong quá trình huấn luyện ViT, so vị trí đặt trước, giữa, cuối MLP. Ở đây m là trung bình các **đầu ra attention riêng từng patch**, vẫn phụ thuộc Q, K và V. Trọng số attention không cần đều. Đặt m sau block cho tác động bằng 0 về mặt đại số với R. Đặt trước MLP tạo thay đổi có thể đo.
- [ResCLIP](https://openaccess.thecvf.com/content/CVPR2025/papers/Yang_ResCLIP_Residual_Attention_for_Training-free_Dense_Vision-language_Inference_CVPR_2025_paper.pdf) tận dụng tương ứng không gian từ attention ở các tầng trung gian cho bài toán dự đoán dày đặc. [DisAmb, mục 4.2](https://openaccess.thecvf.com/content/CVPR2026/papers/Zhou_Modeling_the_Visual_Ambiguity_of_Human_Sketches_CVPR_2026_paper.pdf) nghiên cứu nhiễu do nội dung ngoài đối tượng và huấn luyện với tín hiệu cục bộ. Thí nghiệm ở đây tách vai trò của hai đường đi của cùng một thông điệp trên CLIP đóng băng. Không có mặt nạ hoặc nhãn để quy sự khác biệt cho nền, texture hay hình dạng thuần túy.

## Phạm vi và tái lập

Chỉ số thắng lấy trung bình theo sketch tỉ lệ các photo cùng lớp còn lại bị ảnh mẫu vượt điểm, hòa được nửa điểm. Top 10 đếm hạng trung bình khi hòa nhỏ hơn 11 trên toàn gallery. Đủ 14.179 / 12.694 sketch và 17.100 / 12.552 photo, bao gồm các bản sao. Chấm mAP@all / mAP@200 trong phần 5. Nhãn và ID ảnh nguồn chỉ tham gia đánh giá. Không học, không augmentation, không thích nghi với tập test, không dùng text. Hai phép thử trung bình cố định dùng đúng 4.096 photo seen đã duyệt. Phần còn lại không dùng mốc. Mỗi ảnh test tự tính các giá trị từ chính nó. Các biến thể chẩn đoán không cộng điểm với nhau. Hai split có bốn lớp chung, đã thấy khi phát triển. Khoảng 95% lấy mẫu lại theo lớp 5.000 lần với seed 42, chưa hiệu chỉnh cho nhiều so sánh. Không dùng các phép can thiệp này để chọn lại block hoặc chấm TU.

Kiểm chứng độc lập trên hai T4 gồm chạy lại CLIP gốc, so đường từng patch với chuỗi dài một token và kiểm tra phép tịnh tiến. Tính lại các cấu hình chung ở các cỡ lô khác nhau giữa phần 4 và 5 cho sai khác hạng toàn gallery trung bình tuyệt đối dưới 0,008 bậc, lớn nhất hai bậc. Không có quyết định trúng top 10 thay đổi. Các tệp fixed trong bảng số chỉ chứa trung bình 8 × 768 trên 4.096 mốc.

```sh
python -m pytest -q tests/test_photo_context_origin.py
python -m experiments.photo_context_origin.verify
python -m experiments.photo_context_origin.verify_relay
python -m experiments.photo_context_origin.verify_broadcast
python -m experiments.photo_context_origin.verify_stack
python -m experiments.photo_context_origin.verify_domains
python -m experiments.photo_context_origin.figure
```
