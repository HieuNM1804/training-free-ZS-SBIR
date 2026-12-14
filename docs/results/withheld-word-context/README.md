# Một từ gây trượt do sketch hay vì photo của lớp đó hiếm khi dùng từ này?

**Có một yếu tố gây nhiễu lớn trong phép ghép theo từ và độ tin cậy.** Hai sketch có cùng từ làm đổi kết quả với vai trò trái dấu gần như luôn thuộc hai lớp khác nhau. Vì vậy chênh lệch đã đo [giữa hai vai trò](../word-role-trajectory/README.md) có thể phản ánh cả đặc điểm lớp. Dữ liệu không đủ để tách ảnh hưởng của phong cách vẽ khi đồng thời khớp lớp, từ và log odds.

## 1. Đếm lại trên toàn bộ các phép bỏ từ

Dùng đúng [kết quả bỏ từng từ](../single-word-fragility/README.md) trên 14.179 / 12.694 sketch và toàn bộ gallery. Một sự kiện là một cặp sketch và từ mà việc bỏ đúng số hạng của từ trong W trên mọi photo làm thay đổi việc có ít nhất một photo đúng lớp trong top K. Giữ G cố định. K = 100 / 200. Một từ **cần giữ** nếu bỏ đi sẽ trượt, **gây trượt** nếu bỏ đi sẽ trúng. Không định nghĩa vai trò này cho 601 từ của mọi truy vấn. Một truy vấn có thể tạo nhiều sự kiện.

Xét tất cả các cặp sự kiện có cùng từ và khác photo nguồn. Mẫu số là số cặp. Mỗi cặp chỉ được tính một lần. Dữ liệu có sự phụ thuộc giữa các cặp nên không dùng phép kiểm định nhị thức coi chúng độc lập.

| Cấu hình và phạm vi | Cặp trái vai trò khi cùng lớp | Khi khác lớp |
|---|---:|---:|
| B1 × đồng thuận CLS, mọi sự kiện Ext-1 | 172 / 18.030 (0,954%) | 18.661 / 31.418 (59,396%) |
| B1 × đồng thuận CLS, mọi sự kiện Ext-2 | 244 / 12.526 (1,948%) | 11.444 / 22.560 (50,727%) |
| Đối chiếu từng patch, mọi sự kiện Ext-1 | 68 / 36.685 (0,185%) | 30.566 / 44.945 (68,008%) |
| Đối chiếu từng patch, mọi sự kiện Ext-2 | 70 / 11.718 (0,597%) | 10.252 / 22.833 (44,900%) |
| Đối chiếu từng patch, chỉ một từ quyết định Ext-1 | 0 / 33.861 | 25.342 / 36.282 (69,847%) |
| Đối chiếu từng patch, chỉ một từ quyết định Ext-2 | 4 / 9.759 (0,041%) | 7.543 / 15.890 (47,470%) |

Ở [phương pháp đối chiếu từng patch](../local-lexical-agreement/README.md), có 2.177 / 1.499 sự kiện trên 1.737 / 1.159 truy vấn. Có 197 / 193 tổ hợp từ và lớp lặp lại, trong đó 13 / 14 tổ hợp có cả hai vai trò. Nếu chỉ xét truy vấn có đúng một từ quyết định, còn 131 / 117 tổ hợp lặp và 0 / 1 tổ hợp có cả hai vai trò. Trong phép nội suy hai phía không có trường hợp nào giữ được cả lớp và từ với hai đối chứng trái vai trò. Tần suất theo tổ hợp và tần suất theo cặp trả lời hai câu hỏi khác nhau.

## 2. Có thể dùng 600 từ khác để xác nhận một từ?

Giả thuyết trước khi chạy là một từ hữu ích cũng được ngữ cảnh 600 từ khác ủng hộ. Dùng p của sketch và yᵢ của từng mốc trong 4.096 photo seen không nhãn. Khi kiểm tra từ w, loại đúng w khỏi cả hai phân bố và chuẩn hóa lại. Gọi Cᵢ là xác suất trùng từ trên phần còn lại. Đặt

```text
L(w) = log Eᵢ[yᵢ(w) Cᵢ] − log Eᵢ[yᵢ(w)] − log Eᵢ[Cᵢ].
```

L(w) bất biến nếu chỉ thay p(w) rồi chuẩn hóa lại p, vì tỉ lệ giữa các từ khác giữ nguyên. Hai bảng 601 × 601 tính một lần từ mốc cho phép tính tất cả L trên sketch mà không cần lặp lại việc bỏ từ. Công thức dùng yᵢ(v)/(1−yᵢ(w)) = yᵢ(v) + yᵢ(w)yᵢ(v)/(1−yᵢ(w)) khi v khác w. Kiểm tra trực tiếp 16 hàng đầu mỗi split sai khác dưới 3 × 10⁻¹⁵. Việc giữ tên từ chỉ để chọn cột chẩn đoán sau tính toán. Dữ liệu được chọn theo sự kiện đã biết từ thí nghiệm cũ, nên không báo mAP cho phép đo này.

| L cần giữ trừ L gây trượt sau nội suy cùng từ và log odds | Ext-1 | Ext-2 |
|---|---:|---:|
| Lấy ca gây trượt làm mốc | −0,129 [−0,296, 0,004] | −0,217 [−0,372, −0,001] |
| Lấy ca cần giữ làm mốc | −0,044 [−0,233, 0,094] | −0,147 [−0,311, 0,046] |

Tất cả bốn trung bình đều trái dự đoán. Cả hai nửa mốc chẵn và lẻ cũng cho trung bình âm ở bốn so sánh. Trung vị số mốc hiệu dụng theo trọng số yᵢ(w) chỉ là 16,54 / 20,35 trên các sự kiện đơn. Chênh lệch tuyệt đối trung bình của L giữa hai nửa là 0,269 / 0,193. Mức nhiễu này đáng kể so với hiệu ứng. Khoảng 95% lấy mẫu lại 5.000 lần theo từ, seed 42. Việc cùng phụ thuộc vào lớp và các ảnh chung chưa được loại trừ. Không dùng L hay đảo dấu L để sửa truy hồi.

[Bayesian Conditional Priors](https://arxiv.org/pdf/2606.12925) dùng thống kê đồng xuất hiện của nhãn trong luồng test đa nhãn. Ở đây chỉ dùng mốc seen cố định và tính xác suất trùng giữa hai phân bố sau khi loại ứng viên ở cả hai, với câu hỏi về vai trò xếp hạng của một từ. [FreeDom](https://arxiv.org/pdf/2412.03297) dùng cầu nối qua từ vựng trong chuyển miền. Giữ nguyên từ điển Open Images, không mở rộng bằng gallery hay truy vấn khác.

[Phép tính](../../../tf_sbir/withheld_word_context.py) · [Đối chứng](../../../experiments/withheld_word_context/study.py) · [Ext-1](results/context-sketchy_1.json) · [Ext-2](results/context-sketchy_2.json)

## 3. Một đối chứng chỉ biết lớp và cột từ của photo

Với từng sự kiện (sketch, w), tách số hạng bị bỏ trong S = G ∑ᵥ p(v)y(v). Khi bỏ tất cả các từ khác, hạng theo điểm còn lại trùng với hạng theo G y(w) vì p(w) dương và không đổi giữa các ảnh. Nếu bỏ cả G, thứ hạng chỉ do cột y(w) của photo. Với mỗi loại điểm kiểm tra, xem số photo sai đứng trên photo đúng lớp tốt nhất có nhỏ hơn K hay không. Nếu có thì đoán từ cần giữ. Đây là **đối chứng có nhãn sau khi chấm**. Việc chọn sự kiện để kiểm tra cũng đã dùng đáp án.

| Kiểm tra trên mọi sự kiện | Độ chính xác cân bằng Ext-1 / Ext-2 |
|---|---:|
| Chỉ G, kiểm tra có ảnh đúng | 63,54 / 57,28 |
| Chỉ y(w), kiểm tra có ảnh đúng | 95,15 / 96,58 |
| G y(w), kiểm tra có ảnh đúng | 96,00 / 96,56 |
| Trung bình y(w) ở lớp đúng cao hơn lớp còn lại | 95,83 / 94,62 |
| y(w) trên photo mẫu cao hơn trung bình ảnh sai | 90,76 / 81,87 |
| L(w) từ mốc seen dương | 48,94 / 45,59 |

Độ chính xác cân bằng là trung bình đều của tỉ lệ đoán đúng trong hai vai trò. Với y(w), hai tỉ lệ đó là 98,14% và 92,17% trên Ext-1, 98,39% và 94,77% trên Ext-2. Chỉ xét một từ quyết định cho mỗi sketch, độ chính xác cân bằng đạt 99,09 / 99,76%. Nếu lấy độ chính xác trung bình đều theo **tổ hợp từ và lớp** trên mọi sự kiện, còn 89,77 / 94,84%. Tín hiệu xuất hiện cả khi dùng trung bình theo lớp thay cho trường hợp tốt nhất, nên cần kiểm tra sự phân bố của từ trên các vật thể cùng lớp, ngoài sự phù hợp của ảnh mẫu.

Đây không phải hệ quả bắt buộc của phép cộng. Ví dụ K = 1, điểm gốc khi chưa cộng từ w của ba ứng viên đúng, sai, sai lần lượt là (0,30, 0,35, 0,01). Đóng góp của w là (0,10, 0,01, 0,20). Sau khi cộng, ứng viên đúng đứng đầu dù riêng w ưu tiên ứng viên sai thứ hai. Trên dữ liệu thực, chọn đúng các ca thay hạng ở một ngưỡng vẫn tạo thiên lệch. Chưa có bằng chứng dự đoán được vai trò của một từ trên truy vấn bất kỳ hoặc trên gallery mới. Không dùng xác suất theo lớp, thông tin trúng hay trượt, hay cột gallery trong phương pháp truy hồi.

### Kiểm tra chạy lại

Thử tính thêm AP và precision cho y(w) và G y(w) trong [lượt đầu](../../../experiments/withheld_word_context/boundary.py) phát hiện bất đồng giữa hai cách chấm khi truyền đầu vào double trên Ext-1. Đã dừng lượt đó. [Lượt mới](../../../experiments/withheld_word_context/boundary_replay.py) truyền float32 theo giao thức và kiểm tra với evaluator gốc ở từng lô trên hai split. Tất cả lô đều qua. [Ext-2 lần đầu](results/boundary-sketchy_2.json) và lần mới trả đúng từng số ở mọi cột trừ AP và precision phụ. Các hàng trong bảng trên dùng phép so sánh nghiêm ngặt trước khi đổi thang điểm theo đúng cách đếm sự kiện gốc.

Chạy lại từ pixel khớp toàn bộ trạng thái trước khi bỏ từ. Sau khi bỏ từ, khớp 2.177/2.177 và 1.496/1.499 sự kiện cũ. Ba sai khác ở hai sketch Ext-2 đều có 199 ảnh sai xếp trên, sát ngưỡng 200. Giữ nguyên cả ba trong phân tích chính. Nếu chỉ dùng các lần tái hiện đúng, độ chính xác cân bằng của y(w) trên Ext-2 là 96,576% so với 96,579%. Các lượt dùng cùng OpenAI CLIP ViT-B/32, hai T4 Kaggle, một ảnh gốc, không gradient, giữ mọi photo kể cả bản trùng.

[Kiểm tra sự kiện](../../../experiments/withheld_word_context/association.py) · [Kiểm tra cột từ](../../../experiments/withheld_word_context/verify_boundary.py) · [Ext-1](results/replay-sketchy_1.json) · [Ext-2](results/replay-sketchy_2.json)

## 4. Cùng sketch và cùng ảnh đúng, từ quyết định có lặp lại?

[Hai split chung 2.231 sketch và 2.205 photo](../shared-query-distractors/README.md) của bốn lớp. Với cấu hình cục bộ, 192 sự kiện xuất hiện ở Ext-1 và 141 ở Ext-2. Trong 296 cặp sketch–từ có tác động ở ít nhất một giao thức, 259 chỉ xuất hiện ở một bên, 36 cùng dấu và 1 trái dấu. Với B1 nhân đồng thuận CLS, các số tương ứng là 526, 82 và 4 trên 612. Cả gallery ảnh sai lẫn ngưỡng precision đều khác nhau giữa hai phép chấm.

Có thể tách một phần hai tác động bằng đúng các bộ đếm cũ. Khi chỉ một phép bỏ từ làm đổi trúng sang trượt, số ảnh sai đứng trên sau phép bỏ đó phải là cực đại trên 601 lần. Nếu đổi trượt sang trúng thì là cực tiểu. Hai cực trị đều được lưu, nên có thể đổi K mà giữ cùng điểm và đúng từ đang kiểm tra. Trong 156 trường hợp chỉ một từ quyết định ở Ext-1, 103 vẫn quyết định ở K = 200 trên cùng gallery. Trong 103 trường hợp đó, 75 mất tác dụng khi đổi sang gallery Ext-2 tại **cùng K = 200**. Chiều ngược lại có 108 trường hợp, 85 còn tác dụng tại K = 100 và 51 trong số đó mất tác dụng khi chuyển gallery. Không dùng các ngưỡng chéo để báo điểm chính thức. Sai số số học giữa các lượt riêng có thể ảnh hưởng một số ca sát biên.

Như vậy trạng thái có tính quyết định của một từ phụ thuộc mạnh vào các lớp gây nhầm được đưa vào đánh giá. Việc dự đoán đúng *từ nào hợp với vật thể* và *từ nào làm thay đổi trạng thái tại một ngưỡng cụ thể* cần được đánh giá riêng. Phân tích này dùng các hàng đã chấm độc lập, không sửa thứ hạng hay xây dựng quy tắc theo tên lớp.

[Phép kiểm tra giữa hai giao thức](../../../experiments/withheld_word_context/verify_shared.py)

```powershell
python -m experiments.withheld_word_context.verify_shared
python -m pytest -q tests/test_withheld_word_context.py
python -m experiments.withheld_word_context.verify
python -m experiments.withheld_word_context.association
python -m experiments.withheld_word_context.verify_boundary
```
