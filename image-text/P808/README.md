# P808–810 · Hai cách thay đổi thứ hạng khi sửa một câu

[Thiết kế trước đo](plan.md) · [P808](factorial.csv) · [P809](scale809.csv) · [P810](joint810.csv)

Gọi q là phân bố sketch, x là xác suất của từ w trên một photo và b là tích của q với phân bố có điều kiện của photo sau khi bỏ w. Nếu giữ mọi đối thủ cố định thì S = b + x(q_w − b). Sau chấm, tráo thứ tự hai dãy x giữa các ảnh sau khi sắp xếp ổn định. Với b giữ nguyên, bốn lần tính AP cho phép tách thay đổi phân bố và thứ tự của x bằng trung bình trên hai thứ tự can thiệp. Đây là phép chẩn đoán có dùng gallery, cấm dùng ở suy luận. Các giá trị bằng nhau giữ thứ tự ban đầu. Cột ties đếm các cặp kề hòa. Tác động phụ thuộc lựa chọn phân rã.

P808, 601 tên, 68 sketch harp khác nguồn với mẫu chọn. Câu photo P805 tăng 4,378 AP gồm +3,824 từ thứ tự và +0,554 từ phân bố. Đổi bằng cụm dài cũ cho +2,542 và −3,325. Cùng dữ liệu, dấu phẩy và dấu chấm có tác động thứ tự gần nhau. Thay bằng dịch logit trung bình từ 1.328 ảnh tham chiếu giảm 5,460 với câu thắng. Chỉ hậu kiểm. Bản đầu thiếu biến lưu AP, bản b không qua kiểm tra số. Bản c dùng logits tính cùng ma trận, sai số điểm < 6e−7 và lệch từng AP so P806 tối đa 0,0021 điểm.

P809–810 dùng riêng 32.875 từ. Cache P630, 40 sketch mỗi lớp, gallery đủ và giữ bản trùng. Đổi `a drawing of a w.` sang `a photo of the w.` ở photo. Hai cách đầu chỉ đổi một phía của cạnh tranh theo từ đứng đầu sketch. Bootstrap ghép lớp 10.000 seed 42.

| Điều kiện | Ext‑1 @all | Ext‑2 @200 |
|---|---:|---:|
| DD |76,423|74,508|
| P376 |76,238|74,810|
| Chỉ đổi từ đầu |73,329|68,965|
| Chỉ đổi từ còn lại |75,610|73,539|
| Đổi toàn bộ |76,596|73,880|

Tương tác hai yếu tố +3,895 [3,166, 4,671] và +6,186 [4,417, 8,147]. Với một từ, phần thứ tự −0,598 / −1,029 và phần phân bố −2,312 / −4,816. Không chuyển cách đổi này sang phương pháp. Chạy report.py, report809.py, report810.py tại đây. Mã đo Kaggle là p808c.py, p809.py, p810.py.

## P811–814 · Vì sao khác bản vẽ lại khác AP?

[Trao xác suất một từ](shares811.csv) · [Trao thứ tự](shares812.csv) · [MVP](results813.csv) · [Xác nhận qua bản thứ hai](transfer814.csv)

Trên mẫu P767, 20 nguồn × 2 bản mỗi lớp, P811 và P812 khớp từng AP gốc. Chỉ evaluator biết nhóm. Lấy tổng đóng góp Shapley chia tổng chênh lệch AP tuyệt đối, trọng số theo độ lớn chênh lệch. Khoảng 95% ghép lớp 10.000 lần seed 42.

| Hậu kiểm | Ext‑1 | Ext‑2 |
|---|---:|---:|
| Chênh lệch AP trung bình |20,22|24,99|
| Khối lượng từ đầu bản tốt trong phân rã một từ |25,20%|20,12%|
| Thứ tự từ trong phân rã dãy xác suất |97,01% [95,16, 98,62]|101,20% [97,69, 105,19]|
| Chuyển tiền tố 32, giữ thứ tự tương đối của phần còn lại |58,89%|70,47%|

Khác quy ước nên không cộng các hàng. Tỷ trọng vượt 100% khi đóng góp còn lại âm. Các phân rã phụ thuộc cách ghép và dùng đáp án để định hướng. Không suy ra tỷ lệ lỗi hay điểm thu hồi được. [P750](../P749/README.md) đã tách thứ tự và trọng số theo chiều entropy trên tập tham chiếu. P812 đo trên hai split theo chiều AP, bổ sung thay tiền tố. Không nhận novelty cho phép tráo.

P813 thử trừ đóng góp riêng một patch ở biên tranh chấp từ trong block cuối, giữ nguyên dãy xác suất, xếp lại từ theo biên xấu nhất. Xem [công thức, đối chứng và tiêu chí](plan.md). Mỗi sketch RGB chỉ đọc một lần. Đây là thay thế ở biểu diễn từ, có giữ bước dot của P376. Không tương đương xóa nét trực tiếp trong ảnh.

| Mẫu P767 | Ext‑1 @all | Ext‑2 @200 |
|---|---:|---:|
|DD|76,225|75,998|
|P376|76,177|76,852|
|P813|75,632|76,158|
|Thay đổi so P376|−0,545 [−0,934, −0,199]|−0,694 [−1,304, −0,107]|
|Tráo vị trí riêng từng từ|75,391|76,317|

Loại P813. Từng AP DD và P376 khớp P802. P814 cho thấy sau khi trừ mức xác nhận của bản khác nguồn cùng lớp, phần trăm từ vào được bản thứ hai xác nhận trừ từ ra là −1,53 [−4,05, 0,54] và −1,64 [−4,59, 1,03]. Chưa có bằng chứng xếp từ mới bền hơn. Không điều chỉnh hệ số. Chưa đo chi phí chỉ mục riêng, bộ nhớ đỉnh hay mAP@200 phụ của Ext‑1. Chạy report811.py đến report814.py ở đây với các tệp npz đã lưu.
## P815–819 · Từ chỉ lọt top 32 của một bản

[Ba nhóm cố định](fixed815.csv) · [Tách bốn nhóm](separate816.csv) · [Chọn và đo khác photo](cross817.csv) · [Can thiệp trên bản yếu](direct818.csv) · [Không chọn bản tốt](symmetric819.csv)

P815 cho thấy các từ chỉ thuộc một trong hai top 32 chiếm trung bình 12,1% / 13,0% khối lượng nhưng được phân bổ 60,9% / 70,4% chênh AP. Tỷ lệ này phụ thuộc phép chia nhóm. Phần ngoài cả hai chiếm 28,7% / 15,7%. Cận dưới Ext‑2 là 9,986%, trượt ngưỡng 10%. P816 chia riêng hai nhóm độc quyền. Khi đổi hướng, dấu và tên nhóm cùng đảo nên hiệu hai đóng góp giữ nguyên nếu không hòa. P817 không xác nhận độc lập hiệu này. P818 trực tiếp chọn bản yếu trên một nửa gallery, đo trên nửa kia và đổi vai. Hòa cho đóng góp 0. Tăng trọng số từ bản mạnh cho +12,63 / +15,16 điểm, giảm từ riêng bản yếu cho +2,54 / +5,70. Chia gallery làm thay đổi ý nghĩa tương đối của @200.

P819 giữ đủ gallery, lấy cả hai chiều, không dùng AP chọn. Dùng xác suất từ bản kia cho riêng các từ lọt top 32 của nó và vắng khỏi top 32 gốc. Tăng +5,051 / +5,650 điểm. Bản khác nguồn cùng lớp tăng +7,598 / +6,681. Đây là phép đo chẩn đoán có cặp, không phải một cấu hình hợp lệ.

## P820–823 · Ước lượng từ thiếu trên tập tham chiếu D

[Điểm P820](results820.csv) · [Sự kiện vào top 32](cal821.csv) · [Điều kiện hóa](conditional822.csv) · [Điểm P823](results823.csv)

Dùng riêng 1.328 cặp từ 83 lớp tham chiếu, không dùng ảnh khác khi lập truy vấn. P820 mô hình hóa độ thay đổi log xác suất từ và khoảng cách tới hạng 32 bằng moment Gaussian. Trong nhóm cách hạng 32 dưới 0,25 độ lệch chuẩn, tỷ lệ vào top 32 ở bản thứ hai được dự đoán 44,63%, thực tế 10,79%. P822 điều kiện hóa theo khoảng cách hiện tại, dự đoán 7,46%. Trên bảy khoảng cố định, sai số hiệu chỉnh tuyệt đối có trọng số giảm 0,394 xuống 0,015 điểm phần trăm. Số từ được xác nhận chỉ tăng 0,024 [−0,0004, 0,0493] mỗi truy vấn. Đối chứng khác nguồn cùng lớp tăng 0,023. Hai lần tính dùng cùng tập tham chiếu và chỉ tính một lần.

| Mẫu P630 | Ext‑1 @all | Ext‑2 @200 |
|---|---:|---:|
| DD |76,423|74,508|
| P376 |76,238|74,810|
| P820 |76,021|74,946|
| P823 |76,154|74,729|
| P823 ghép khác nguồn cùng lớp |76,153|74,729|

Loại cả hai. P823 giảm 0,085 / 0,081 điểm so với P376. Kiểm tra khớp từng điểm gốc và P820 ở report823.py. Mô hình chỉ biết khoảng cách biên của một từ, bỏ qua quan hệ với các từ khác. Giảm sai số dự báo trung bình theo khoảng chưa chứng minh chọn đúng tọa độ cần bù.

## P824–826 · Tác động của tên lớp và các từ đi kèm

[Đối chứng](identity824.csv) · [Tách tên](name825.csv) · [Đóng góp](contrib826.csv)

Mỗi hàng là chênh lệch mAP so với P376 trên mẫu P767. Chỉ dùng cặp ở evaluator để xác định thông tin còn thiếu. Các hàng dùng chung bộ 32.875 từ, đủ gallery, không có phương pháp nào được dùng bản thứ hai khi truy hồi thực tế.

| Hậu kiểm | Ext‑1 | Ext‑2 |
|---|---:|---:|
| Đặt xác suất cho các từ riêng của bản kia |+5,051|+5,650|
| Tráo trọng số trên đúng tập từ |+4,141|+3,558|
| Dời sang từ có hạng sát bên |−0,891|−1,557|
| Dùng từ của lớp khác |−24,598|−30,533|
| Chỉ thay xác suất của tên đúng |+4,336|+4,172|
| Giữ nguyên tọa độ tên, thay từ còn lại |+3,103|+4,080|

P825 giữ nguyên tọa độ tên, kể cả khi tên thiếu khỏi từ điển. P826 cho thấy 124/1.000 và 116/840 truy vấn mà chỉ bản cho lọt tên đúng vào top 32 đã đóng góp 3,049 / 3,188 điểm mAP. Trên phần còn lại, đóng góp ròng +0,054 [−0,623, 0,809] / +0,892 [−0,450, 2,405]. Khi sketch nhận đã có tên đúng trong top 32, mức đổi AP trung bình là −0,602 / −1,061. Không suy ra tác động nhân quả của tên hay khả năng dùng cặp khi suy luận. Trước P825 đã sửa kiểm tra đối chiếu từ cột CLS sang natural49 của P376. Top 32 khớp 1.840/1.840, sai số AP tối đa 0,022 điểm giữa hai phiên.

## P827–828 · Giới hạn của bốn cách đọc

[Dự báo](predict827.csv) · [Cận trên](oracle828.csv)

Trong các sketch đã thiếu tên, độ bất đồng hai query đạt AUROC macro 0,510 / 0,512 và độ bất định đạt 0,481 / 0,500 trên lớp có đủ hai nhóm. Không dùng làm cổng chọn. Dùng đáp án chọn AP lớn nhất từng sketch giữa DD, CLS, natural49 và fixed50 cho 79,2593 trên toàn Ext‑1 và 80,3548 trên toàn Ext‑2. Chỉ 22/124 và 22/116 trường hợp tên chỉ có ở bản cho được bốn cách đọc đưa trở lại top 32. Cận loại việc chỉ chọn giữa bốn thứ tự đã lưu. Không giới hạn biểu diễn mới.

### Tái lập và hướng tiếp

Chạy `report.py` rồi `report809.py` đến `report828.py` tại đây. P808 dùng bản c. Dùng cache P630 và P720 khi chạy lại GPU. Đã kiểm tra các báo cáo từ NPZ và checksum P376. Tham khảo [phân rã CLIP](https://arxiv.org/abs/2310.05916) và [biểu diễn xác suất](https://arxiv.org/abs/2101.05068). Không nhận novelty cho hai cơ chế này. Cần kiểm tra liệu các giá trị theo vùng trước block cuối có phân biệt được từ thiếu với từ sát hạng trong chính sketch, trước khi phát triển cơ chế suy luận mới.
