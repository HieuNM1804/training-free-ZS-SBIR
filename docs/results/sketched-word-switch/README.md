# Khi patch làm CLIP đổi từ, người vẽ có nhấn vào đúng vùng đó không?

[Phân rã thứ tự và xác suất](../photo-preference-depth/paths.md) cho thấy ở phía photo, thông điệp cuối của 49 patch làm tăng mAP khi nó đổi thứ tự các từ. [So sánh bản đồ attention với độ tương phản](../paired-patch-support/README.md) cho thấy một vùng thường được chọn cũng có thể có ích cho nhiều ảnh khác cùng lớp. Hai kết quả chưa trả lời liệu **vùng trực tiếp làm đổi quyết định giữa hai từ** có được người vẽ nhấn mạnh hơn hay không.

Phép đo này quay về OpenAI CLIP ViT-B/32 nguyên bản, không phản chiếu, không mốc seen. Ở từng photo, trước tiên đọc CLS cuối trong điều kiện không có phần đóng góp của 49 patch ở attention 12. Giữ phần tự chú ý, bias và trọng số tính trên toàn bộ chuỗi. MLP và hai phép chuẩn hóa đầu ra vẫn hoạt động. Gọi kết quả là u₀. Đầu ra đủ là u₁. Cả hai chỉ dùng một lượt qua 11 block đầu trên cùng ảnh RGB.

Chọn từ a có logit lớn nhất ở u₁ và từ b mạnh nhất ở u₀ trong các từ khác a. Với photo đổi quyết định, b là chính từ cũ. Với photo không đổi, b là từ xếp thứ hai trước thông điệp. Đo hai nhóm riêng. Từ điển là 601 từ công khai. Không đánh đồng từ đứng đầu của CLIP với nhãn thật.

## Tách vị trí và nội dung phân biệt hai từ

[Gandelsman và cộng sự, mục 3.3](https://arxiv.org/html/2310.05916v4) phân bổ các thành phần attention cho vị trí rồi đọc chúng theo hướng text. [Wang và cộng sự, ICCV 2023](https://openaccess.thecvf.com/content/ICCV2023/papers/Wang_Counterfactual-based_Saliency_Map_Towards_Visual_Contrastive_Explanations_for_Neural_Networks_ICCV_2023_paper.pdf) dùng ví dụ phản thực để phân tích bằng chứng thuận và nghịch cho các quyết định. [Sain và cộng sự, mục 3](https://arxiv.org/pdf/2303.13440) dùng thay đổi vị trí patch trong huấn luyện để kiểm tra khớp hình dạng. Ở đây giữ nguyên ảnh đầu vào và chỉ can thiệp vào thông điệp ở CLS. Không học prompt hay tối ưu ảnh.

Dùng [phép phân bổ theo hai đầu mút](../../../tf_sbir/patch_logit_evidence.py) qua LayerNorm, hai lớp tuyến tính, QuickGELU và chuẩn hóa L2 để được u₁ − u₀ = Σᵢ δᵢ. Tại mỗi hàm vô hướng dùng độ dốc dây cung giữa hai đầu mút. Với phép chia cho độ dài, tách hiệu của tích thành hai phần bằng cách dùng trung bình hai đầu mút cho từng thừa số. Đây là một quy ước cộng đúng tổng. Các hạng theo vị trí không nhất thiết bằng tác động của việc bỏ từng patch riêng lẻ.

```text
dᵢ = 100 δᵢ · (tₐ − tᵦ)                D = Σᵢ dᵢ
pᵢ = ‖δᵢ‖ / Σⱼ ‖δⱼ‖
mᵢ = pᵢ D                               eᵢ = dᵢ − mᵢ
```

D là thay đổi biên logit của a so với b. D dương theo cách chọn ở nhóm đổi từ. Không lấy riêng dấu đó làm bằng chứng. Bản đồ m phân bổ **đúng cùng tổng D** theo độ lớn đóng góp của từng vị trí, bất kể nó hướng về từ nào. Tổng e bằng 0. Nếu mọi δᵢ cùng hướng, e triệt tiêu. Khi chiếu riêng lên từng từ, trừ trung bình các vector text để tách thuận a và thuận b theo cùng quy ước, hiệu vẫn là e.

Kiểm tra bằng phép can thiệp thứ hai. Lần lượt trừ một thông điệp patch khỏi CLS tại đầu vào MLP 12, tính lại cả đường trực tiếp, MLP và phép chuẩn hóa. Đặt δᵢ bằng u₁ trừ đầu ra tương ứng rồi lặp đúng phép phân bổ trên với độ lớn mới. Các tác động xóa riêng có thể không cộng đúng u₁ − u₀. Đây là chẩn đoán nội bộ, không tạo thêm ảnh hoặc lấy trung bình nhiều dự đoán để truy hồi.

## Đối chứng cố định photo

Ở mỗi sketch, lấy căn trung bình phương sai ba kênh trong từng ô 32 × 32 của tensor CLIP đầu vào, trừ trung bình và chuẩn hóa 49 số về độ lệch chuẩn 1. Gọi bản đồ này là s. Độ tương phản không tương đương với mặt nạ vật thể hay số nét.

Với mọi cặp sketch và photo, lấy tích vô hướng s với d, m, e và các đối chứng. Tính thêm chênh lệch logit hai từ a, b ở sketch. **Sau khi tính điểm**, đối chiếu bản vẽ của photo với trung bình mọi bản vẽ cùng lớp nhưng khác nguồn cho đúng photo và hai từ đó. Hiệu theo bản vẽ có đơn vị logit nhân độ tương phản đã chuẩn hóa. Các hiệu cho d, m, e vẫn cộng đúng quan hệ tuyến tính. Mỗi bản vẽ có một phiếu.

Lần kiểm tra chặt hơn ghép từng cặp bản vẽ của cùng một photo. Đếm tỷ lệ bản vẽ có s · e lớn hơn cũng có biên logit a trừ b lớn hơn. Hòa ở bản đồ được nửa điểm, loại cặp có cùng giá trị đích khỏi tỷ số vì không có chiều so sánh. Đo thêm trên các cặp thực sự chọn khác từ khi chỉ được chọn a hoặc b. Thay template drawing bằng template photo chỉ trong phép đo đối chứng này và khi đo biên, không đưa cả hai vào truy hồi. Tất cả ảnh được mã hóa độc lập trước khi ghép bản vẽ.

[Ba dự đoán khóa trước khi chạy](../../../experiments/sketched_word_switch/study.py) yêu cầu trên cả hai split ở nhóm đổi từ có hiệu dương cho e với cả hai phép đo, phần e vượt một nửa hiệu của d, và khi so các bản vẽ cùng nguồn thì từ a được ưu tiên hơn ở bản vẽ nhấn mạnh các vị trí có e cao hơn.

## Kết quả

Trong tổng số 17.100 / 12.552 photo của Sketchy Ext-1 / Ext-2, có **8.786 / 7.010** dòng đổi từ khi khôi phục thông điệp patch. Ở các photo có bản vẽ, có 1.323 / 1.030 nguồn đổi từ, tương ứng 7.267 / 6.115 sketch. Trên nhóm này, biên a trừ b trung bình chuyển từ −1,263 / −1,053 lên +2,735 / +2,930. Đếm theo sketch. Có 12,23% / 13,93% trường hợp có ít nhất một patch mà khi chặn riêng thông điệp của nó, b vượt lại a. Phép kiểm tra chỉ so hai từ, không đòi hỏi b đứng đầu cả từ điển.

### Vị trí có liên quan đến đúng ảnh mẫu

Bảng đo trung bình **bản vẽ thật trừ bản vẽ khác nguồn cùng lớp**, cùng photo, nhóm đổi từ. Khoảng 95% lấy mẫu lại 5.000 lần theo lớp với seed 42.

| Bản đồ | Ext-1 | Ext-2 |
|---|---:|---:|
| Toàn bộ thay đổi biên d | 1,873 [1,356, 2,437] | 2,021 [1,527, 2,545] |
| Cùng tổng, phân bổ theo độ lớn m | 0,649 [0,500, 0,802] | 0,746 [0,529, 0,987] |
| Phần dư theo hướng e | 1,224 [0,812, 1,676] | 1,275 [0,954, 1,596] |
| Tác động khi chặn riêng từng patch | 1,108 [0,807, 1,429] | 1,222 [0,950, 1,489] |
| Phần dư khi chặn riêng | 0,795 [0,533, 1,080] | 0,859 [0,661, 1,060] |

**Hai dự đoán đầu đạt.** Sau khi trừ m còn 65,3% / 63,1% hiệu ban đầu. Hiệu của e trừ một nửa hiệu của d là +0,287 [0,118, 0,469] / +0,265 [0,159, 0,393]. Ở phép chặn từng patch, hai hiệu tương ứng là +0,242 / +0,248 và các khoảng vẫn nằm phía dương. So từng từ với tâm từ điển, phần dư của a cho +1,383 / +1,593 và của b cũng dương +0,160 / +0,318. Lợi thế ở những vùng được vẽ đến chủ yếu từ mức ủng hộ a mạnh hơn. Với nhóm giữ nguyên từ đầu, hiệu e còn +0,604 / +0,620.

### Quyết định trên sketch lại chủ yếu giống những bản vẽ khác cùng lớp

Giữ cố định a và b do photo chọn. Với template drawing, tỷ lệ a thắng b ở bản vẽ thật là 73,19% / 72,38%, ở các bản vẽ khác nguồn cùng lớp là 73,01% / 72,96%. Hiệu +0,19 [−0,87, 1,24] / −0,58 [−1,65, 0,70] điểm phần trăm. Dùng cùng template photo cho sketch cho +0,08 / −0,57 điểm. Như vậy mức ủng hộ tuyệt đối cao có thể xuất hiện cả trên bản vẽ không cùng nguồn.

**Dự đoán thứ ba chưa có bằng chứng vững.** Trên 17.646 / 16.197 cặp vẽ lại những photo đổi từ, s · e và biên từ ở sketch cùng thay đổi một chiều trong 51,51% [49,89, 53,61] / 50,76% [49,17, 52,32] số cặp. Ở 3.312 / 3.119 cặp chọn khác từ, tỷ lệ dự đoán đúng chiều là 52,69% [49,06, 56,55] / 49,86% [45,93, 54,24]. Kết quả chưa cho phép dùng s · e làm chỉ báo tin vào từ mới khi xử lý một bản vẽ cụ thể.

### Phạm vi kết luận

Cùng nguồn có thể khớp do tư thế, tỷ lệ, bố cục hoặc cách đặt vật thể trong khung hình. Một patch cuối đã tiếp nhận thông tin từ các vị trí khác. Phép đo không chỉ ra pixel gốc hay tách được vật thể, nền và texture. Quan trọng hơn, trừ độ lớn vẫn chưa chứng minh e gắn với nghĩa riêng của hai từ. [Đối chứng giữ mọi logit ở cả hai đầu](plane.md) tách phần hình học có thể tạo dấu hiệu này.

## Tái lập

T4 Kaggle, CLIP ViT-B/32 gốc. Dùng toàn bộ 14.179 / 12.694 sketch, tất cả photo theo thứ tự chuẩn, kể cả các tệp trùng. Đối chứng dùng 8.029.420 / 7.693.378 cặp có thứ tự khác nguồn. Mỗi so sánh bản vẽ thật với bản vẽ khác lấy trung bình các đối chứng cho bản vẽ đó trước, rồi tính trung bình qua các bản vẽ thật. Các cặp vẽ lại không có thứ tự được tính một lần. Bốn lớp trùng giữa hai split. Kết quả thăm dò chưa hiệu chỉnh cho nhiều phép thử. Sai số khôi phục biên lớn nhất dưới 0,000026 ở thang logit 100. Không chấm TU, không thay đổi điểm truy hồi chính.

[Mã phân bổ và chặn](../../../tf_sbir/sketched_word_switch.py) · [Ext-1](results/switch-sketchy_1.json) · [Ext-2](results/switch-sketchy_2.json)

```powershell
python -m pytest tests/test_sketched_word_switch.py -q
python -m experiments.sketched_word_switch.verify
```
