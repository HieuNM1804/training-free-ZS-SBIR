# MLP11 thay đổi cách chọn patch và nội dung đọc được ra sao?

Đây là chẩn đoán trên Sketchy Ext‑1. Dùng CLIP ViT‑B/32 khóa trọng số, 14.179 sketch, 17.100 photo, 25 lớp, giữ nguyên mọi ảnh trùng. Không dùng ảnh seen, augmentation hoặc dữ liệu gallery khi trích xuất. Đơn vị bất định là lớp truy vấn với 5.000 lượt bootstrap ghép cặp, seed 42. Khoảng 95% có điều kiện trên gallery và các phân tích thăm dò. Không dùng để suy rộng sang tập khác.

## Khoảng cách tăng chưa đủ để kết luận biểu diễn kém đi

Trên 35.852 cặp bản vẽ cùng nguồn, xét biên là cosine trung bình với ảnh cùng lớp trừ ảnh khác lớp, bỏ ảnh nguồn khỏi vế dương. Xác định bản yếu hơn bằng biên trước can thiệp trên nửa dữ liệu đối diện. Khi giữ gallery cuối, bản yếu vẫn tăng biên 0,09652 ở MLP10 và 0,07659 ở MLP11. Độ lệch tuyệt đối trong cặp tăng 0,04251 và 0,03140. Chia độ lệch trung bình cho trung bình trị tuyệt đối của biên, mức thay đổi còn +0,02290 [−0,00614, +0,04962] và −0,00381 [−0,02941, +0,02076]. [Số liệu](mlp_margin.txt).

Khoảng cách bình phương giữa hai bản vẽ cùng nguồn tăng từ 0,58820 lên 0,67788 sau MLP11. Khoảng cách khác lớp tăng nhanh hơn, từ 1,31457 lên 1,60886. Tỷ số giảm 0,02610 [0,00942, 0,04354]. Tỷ phần năng lượng giữa các lớp tăng 0,03398 [0,01571, 0,05521]. [Thiết kế](angles-plan.md) và [số liệu](angles.txt).

Phân biệt ba hiệu ứng. Khi cả hai miền cùng thay trạng thái, biên tăng 0,10282 ở MLP11 trên 14.178 sketch có bản vẽ khác. Giữ gallery cuối và chỉ chuyển sketch, biên tăng 0,08912 trên toàn bộ sketch. Dùng trung bình hai nửa mỗi vế và trọng số nghịch số bản vẽ cùng nguồn cho từng cặp thu được 0,08913. Hai cách cuối gần trùng nhau.

## Giữ K, kiểm tra V

`0` là ngay trước MLP11, `1` là ngay sau. K quyết định attention của truy vấn tiền tố cố định trên 49 patch. V quyết định nội dung được đọc. K và V đều qua cùng LayerNorm. Mỗi dòng trong bảng có phía đối diện ở `11`.

| Phía được thay | K0 V0 | K1 V0 | K0 V1 | K1 V1 | ΔK trung bình | ΔV trung bình |
|---|---:|---:|---:|---:|---:|---:|
| Sketch | 65,6245 | 67,4710 | 67,3770 | 69,1590 | +1,814 [1,140, 2,584] | +1,720 [−0,578, 4,107] |
| Photo | 65,9116 | 68,5820 | 67,4886 | 69,1590 | +2,170 [1,407, 2,977] | +1,077 [−0,606, 3,029] |

[Thiết kế](readgate-plan.md) và [bảng đầy đủ](readgate.txt). Hiệu ứng trung bình lấy đều hai thứ tự đổi K và V. Trên photo, tương tác K × V là −1,000 [−1,417, −0,562]. Không cộng các mức tăng riêng lẻ để dự báo phương pháp. Khi giữ K cuối, V làm tăng biên lớp ở cả 25 lớp trong cả hai miền, song AP giảm ở 12 lớp mỗi miền, trong đó 10 lớp trùng nhau. Trong nhóm giao này có 5.764 sketch. Nhóm được xác định sau khi xem kết quả.

Giữa bốn trạng thái sketch với gallery cuối cố định, nếu biết nhãn và chọn trạng thái cho từng lớp thì trần mẫu là 70,6645. Cho phép chọn riêng theo nguồn lên 71,2721 và từng sketch lên 72,0994. Nếu chỉ chọn K với V cuối thì trần theo sketch là 69,7796. Chỉ chọn V với K cuối đạt trần 71,4965, cần thu được 95,44% phần cải thiện lý tưởng để đạt 71,39. Đây là trần dùng đáp án, không phải điểm hợp lệ. Chúng không giới hạn cơ chế tạo vector mới hoặc thay đổi gallery.

## Tách phần đóng góp theo thứ hạng

[Hoán đổi phân phối](transport-plan.md) giữ K cuối. Với hai phân phối điểm ảnh đúng và ảnh sai, thay lần lượt từng phân phối rồi lấy trung bình hai thứ tự. Trước khi ghép, chuẩn hóa điểm theo ảnh sai bằng trung bình và độ lệch chuẩn hoặc trung vị và khoảng tứ phân vị. Hai phép đổi đơn điệu này bảo toàn AP ở hai đầu. [Sai lệch trung bình tuyệt đối](transport.txt) với evaluator dưới 0,00000016 AP. Trong 10 lớp cùng giảm, đổi V photo mất 2,946 điểm, phần quy cho phân phối ảnh đúng là 2,694 hoặc 2,539 điểm. Ở sketch, phần này đổi dấu tùy chuẩn hóa. Không thể quy riêng cho một phía bằng phép hoán đổi đó.

Để tránh phụ thuộc vào hệ tọa độ, với mỗi lớp sai c tính

$$L_c(q)=\frac{1}{|P_q|}\sum_{p\in P_q}\frac{\#\{j:y_j=c,\ r_j<r_p\}}{r_p},\qquad \sum_c L_c=1-AP(q).$$

[Phép đo](rivals-plan.md) lấy ΔL khi đổi V và [kết quả](rivals.txt) trên 14.178 sketch có bản vẽ khác. Nếu biết hết đáp án, một đối thủ duy nhất có mức tăng L lớn nhất trung bình là 3,166 điểm với sketch, 2,740 với photo. Dự báo đối thủ bằng tất cả bản vẽ cùng lớp khác nguồn thu được 1,914 và 1,425 điểm. Khi dùng cùng số bản vẽ, lợi thế riêng của bản vẽ cùng nguồn so với khác nguồn là 0,127 [0,064, 0,199] và 0,258 [0,170, 0,353]. Đây là khối lượng mất trên đối thủ được chọn, không phải mức mAP có thể lấy lại bằng cách xóa ảnh đối thủ. Mọi ảnh vẫn được giữ. Vì nhiều cặp dùng chung gallery, có thể chỉ là thay đổi mức nhầm phổ biến có sẵn.

## Đối thủ mới hay mức nhầm cũ?

[Thiết kế bốn góc](corners-plan.md) và [kết quả](corners.txt) trên cả 14.179 sketch. Giữ K cuối và đổi V từ trước sang sau MLP11, lần lượt theo cặp (sketch, photo). mAP là 66,696 ở (0,0), 68,582 ở (1,0), 67,471 ở (0,1) và 69,159 ở (1,1). Tương tác −0,198 [−3,176, +2,936] chưa đủ kết luận. Ba góc chung khớp từng giá trị L đến 1e−12, AP khác evaluator gốc trung bình tuyệt đối dưới 1,65e−7 do thứ tự khi điểm bằng nhau và độ chính xác số.

Đối thủ dự báo từ thay đổi ΔL ở các nguồn khác cùng lớp mang thêm 2,420 [1,606, 3,313] điểm tổn thất phía sketch và 1,836 [0,910, 2,937] phía photo so với dự báo từ mức L ban đầu. Hiện tượng còn thấy khi chuyển sang tỷ lệ cặp đúng sai bị đảo, với +0,263 và +0,191 điểm. Dùng thay đổi của phía đối diện để dự báo không vượt chọn ngẫu nhiên ổn định trên AP. Đây là căn cứ để kiểm tra vai trò của từng cặp lớp. Chưa thể kết luận lỗi do địa điểm, texture hay hình dạng đối tượng.

## Hiệu ứng riêng của lớp truy vấn

[Chia theo nguồn](columns-plan.md), 50/50 cho mỗi lớp, đo trên nửa không dùng chọn đối thủ, đổi vai rồi lấy trung bình. [Bảng](columns.txt) cho mỗi lớp một phiếu. Chọn đối thủ theo lớp truy vấn so với đối thủ có mức tăng tổn thất cao nhất trên 23 lớp khác cho chênh lệch 0,664 [0,071, 1,516] điểm ở sketch và 0,554 [0,273, 0,911] ở photo. Với tỷ lệ đảo cặp là 0,046 [0,010, 0,092] và 0,042 [0,017, 0,074]. Sau khi trừ hàng và cột, tỷ số tích chéo giữa hai nửa còn 0,749 và 0,835 theo kế hoạch. Đây là tỷ số trên ma trận tổn thất, không phải tỷ lệ lỗi đã giải thích. Hệ số 24/25 trong kế hoạch chỉ gần đúng. Với mô hình cộng hàng và cột, phép trừ trung bình hàng rồi ước lượng cột trên 23 lớp khác và trừ trung bình hàng lần nữa co hiệu ứng cột đi 1−1/(24×23). Dùng nghịch đảo 552/551 tái tạo đúng trên đối chứng cộng, cho tỷ số 0,751 và 0,837. Chỉ số đồng hướng hai phía là hai lần tích chéo khác nửa chia tổng hai tích chéo nội phía, đạt 0,149 [−0,143, 0,389]. Khoảng theo 25 hàng có điều kiện trên dự báo đã ước lượng và gallery chung. Một dịch chuyển chung trong không gian cosine vẫn có thể dẫn đến thay đổi AP khác nhau theo lớp.

## Đối chứng dịch chuyển và thông tin nhãn

[Thí nghiệm dịch chuyển](offset-plan.md) so góc K1V0 là x, K1V1 là y, d là trung bình y−x trên một nhóm. Với x+d không chuẩn hóa lại, một d chung cho mọi photo chỉ thêm hằng số theo truy vấn, vì thế AP giữ nguyên. Thay mọi sketch bằng x+d chung tái tạo một phần thay đổi tổn thất theo cặp lớp, tích chéo phần dư chia tích chéo thật còn 0,563. Với d theo lớp, tỷ số còn 0,154 ở sketch và 0,085 ở photo. Đây là đối chứng dùng nhãn trên cùng dữ liệu. [Kết quả](offset.txt) tính đều theo lớp và nửa nguồn.

[Đối chứng nhãn](label-plan.md) phía sketch bỏ mọi bản vẽ cùng nguồn khi ước lượng d. Trong [kết quả theo truy vấn](label.txt), x+d đạt 75,295. Chỉ cần thay d bằng hướng tâm x của lớp với **cùng độ dài** đã đạt 79,086, hơn 3,791 [0,762, 6,541]. Trừ tâm miền khỏi tâm lớp trước khi lấy hướng đạt 87,263. Cả ba đều biết nhãn truy vấn và không hợp lệ khi truy hồi. Không có bằng chứng để coi mức tăng của trung bình V là hiệu ứng đặc thù cho MLP11.

Chiếu d lên span(x,y) giữ trung bình 74,855% năng lượng nhưng chỉ được 69,677. Phần trực giao dùng nhãn cho 72,895. Đây là chẩn đoán L2, không phải trần AP. Không suy ra được cách khôi phục phần đó từ một ảnh. Vì vậy dừng hướng chọn K/V hoặc nội suy hai trạng thái để cứu kết quả.

## Hướng lớp còn lại trong patch

[Thử nghiệm đầu](span-plan.md) lấy 48 hiệu của 49 value sau phép chiếu tuyến tính chung cho các head. Bình phương chuẩn hình chiếu của hướng tâm lớp photo đã trừ trung bình miền lên không gian này được đo sau khi loại mặt phẳng của x và y khỏi cả hai. [Kết quả](span.txt) là 36,22% với patch của chính sketch và 40,54% khi mượn patch từ sketch cùng lớp khác nguồn. Mốc ngẫu nhiên đẳng hướng là 48/510, nhưng không gian patch khác lớp thật cho 23,09%. Không dùng mốc đẳng hướng để đánh giá tính đặc thù lớp.

[Đối chứng đối xứng](plane-plan.md) bỏ cả hai nguồn khi lập tâm, so với cùng tập bốn sketch giữ nguyên mã ảnh. [Chênh lệch năng lượng của chính sketch trừ sketch cùng lớp khác nguồn](plane.txt) là +0,064 điểm phần trăm [−0,163, +0,298] khi giữ nguyên không gian. Khi loại mặt phẳng của truy vấn, chênh lệch thành −4,308 điểm [−4,801, −3,768]. Khi loại mặt phẳng của bản vẽ đối chứng, chênh lệch thành +4,338 điểm [3,744, 4,954]. Không có cơ sở nói chính sketch thiếu thông tin vì chênh lệch âm ban đầu. Trong không gian nguyên vẹn, patch của sketch giữ 50,81% năng lượng của hướng lớp photo so với 21,58% ở lớp khác. Hướng lớp ở đây chỉ có được nhờ nhãn. Phép chiếu này không cho biết cách lấy ra một vector có ích khi chỉ có một ảnh.

## Kiểm tra dấu có thể lấy từ một ảnh

[Đối chứng ô có nét](ink-plan.md) trên 14.179 sketch có đủ hai loại ô. Sau khi chiếu bỏ x và y, cosine của chênh lệch trung bình value giữa ô có cạnh và ô phẳng với hướng lớp photo là 0,03992. [Hoán vị giữ vị trí theo đối xứng lưới](ink.txt) cho 0,02799, còn chênh 0,01192 [0,00145, 0,02248], dương ở 15/25 lớp. Vượt điều kiện dấu nhưng chưa chứng minh có thể tăng AP. Không dùng hoán vị để tạo ảnh hoặc điểm truy hồi.

[Trung bình value](uniform-plan.md) có cosine với hướng lớp photo là +0,26495 trước chiếu, −0,15079 khi loại y và −0,15860 khi loại cả x,y. Hướng trung bình của một sketch khác lớp sau cùng phép chiếu cho −0,17331. Trên các cặp sai thật, lấy tổng vector photo đúng trừ sai với trọng số nghịch hạng photo đúng rồi chuẩn hóa sau chiếu. Cosine với hướng trung bình trên chính ảnh là −0,02633 [−0,05378, +0,00025], cao hơn đối chứng khác lớp 0,02391 [0,01327, 0,03456]. [Số liệu](uniform.txt). Loại cách giải thích rằng thành phần trung bình mang nhiễu đặc thù từng sketch cần trừ đi. Dấu phụ thuộc hệ tọa độ. Hướng sửa cặp là chẩn đoán, không phải gradient của AP.

## Tái lập và phạm vi

Phân tích mới chạy trên Kaggle Tesla T4, nhánh `research/sketch-first-hit`, nền `e04f01ef40504c31c564b8cfdf6853175ac83488`. Đầu đọc cũ có [mã trích xuất](provenance/kv.py.txt), [giao thức](provenance/kv-protocol.md) và manifest [sketch](provenance/kv-sketch.json), [photo](provenance/kv-photo.json). Tại thư mục gốc worktree, chạy `python -X utf8 -m experiments.ext1_pair_replay.verify` để tái tạo báo cáo CPU từ kết quả đã lưu và kiểm tra liên kết. Bước này không trích xuất lại dữ liệu trên GPU. Các điểm oracle, hoán vị và thống kê lớp chỉ dùng phân tích. Chưa có phương pháp hợp lệ mới đạt 71,39.

## Chọn cặp xếp sai từ bản vẽ khác

[Thiết kế](selection-plan.md) và [kết quả](selection.txt). Sau chiếu bỏ cùng mặt phẳng của sketch đang xét, hướng sửa lỗi xếp hạng của nó có cosine 0,03274 với hướng sửa lỗi của sketch khác lớp, 0,70424 với cùng lớp khác nguồn và 0,76924 với cùng nguồn. Chênh lệch hai nhóm sau là 0,06500 [0,04879, 0,08246], dương ở 24/25 lớp. Hai sketch cùng lớp dùng chung tập ảnh đúng và sai nên phần chung 0,70424 chưa chứng minh lỗi nội tại của encoder. Cần kiểm tra trên các nửa gallery không giao nhau và trừ hướng tạo bởi nhãn lớp. Hướng trung bình value của chính sketch có cosine −0,06754 với hướng sửa lỗi bản khác cùng nguồn. Đối chứng lấy trung bình value từ lớp khác còn âm hơn, −0,08910. Không có bằng chứng vững để dùng trừ trung bình làm phương pháp.

Lượt tải đầu của phép đo từng query bị lỗi mã hóa. Đã đối chiếu với phép đo uniform trên Kaggle, gom đúng các tổng theo lớp bằng `selection_reduce.py`, kiểm tra SHA-256 của `selection_sums.npz` và đối chiếu tổng theo lớp một lần nữa cục bộ. Các tổng và số lượng này đủ cho phép bootstrap theo lớp đã định. Sau đó đã khôi phục đủ dữ liệu từng query bằng cách tải từng phần nhỏ, kiểm tra SHA-256 và xác nhận tổng từng lớp khớp hoàn toàn.

## Kiểm tra lỗi có lặp lại trên hai nửa gallery

[Thiết kế](halves-plan.md) tách ID photo trong mỗi lớp thành hai nửa và đổi vai, dùng toàn bộ 17.100 ảnh kể cả ảnh trùng. Trong mỗi nửa, tính riêng tổng có trọng số các hiệu ảnh đúng trừ ảnh sai vượt lên. Loại thành phần song song với hiệu hai tâm đúng và sai của chính nửa đó, chuẩn hóa. Đây là phép đo riêng, không chiếu bỏ x và y. [Kết quả](halves.txt) cho cosine 0,90950 giữa hai nửa khi giữ sketch, 0,57986 khi thay bằng bản vẽ cùng nguồn, 0,49606 khi thay bằng bản cùng lớp khác nguồn và 0,08241 khi thay bằng bản khác lớp. Lợi thế cùng nguồn là +0,08380 [0,06100, 0,11008], dương ở 24 lớp. Giữ đúng bản vẽ thêm +0,32964 [0,28495, 0,37374] ở 25 lớp. Các số này đo tính lặp lại của hướng lỗi, không đo số điểm mAP thu hồi được. Gỡ một hướng tâm lớp chưa gỡ mọi thông tin nhãn. Các bản sao khác ID có thể nằm ở hai nửa. Đây vẫn là phân tích phát triển, không phải kiểm định độc lập.


## Giữ riêng phần vuông góc với cả hai hướng

[Đối chứng cuối](condition-plan.md) loại đồng thời hướng tâm đúng trừ sai và chính vector dùng xếp hạng của từng sketch. [Kết quả](condition.txt) tái tạo hai điều kiện trước. Với hai nửa gallery rời nhau, chênh lệch cosine cùng nguồn so với cùng lớp khác nguồn còn 0.075262 [0.056194, 0.096954], dương ở 25/25 lớp. Cùng một sketch so với bản vẽ khác cùng nguồn chênh 0.352838 [0.306869, 0.398177]. Vẫn còn khả năng lỗi lặp do hình học chung của các lớp ảnh khó. Không đồng nhất các hiệu số này với tỷ trọng mất mAP hoặc bằng chứng nhân quả về hình dạng. Không chuyển sang MVP từ các đối chứng dùng nhãn này.

## Hiệu chỉnh kết luận bằng nhãn giả

[Thiết kế](nullrank-plan.md) giữ nguyên ranking và số ảnh đúng mỗi lớp trong từng nửa. Khi hoán vị nhãn của N ảnh với m ảnh đúng, hệ số kỳ vọng của vector photo tại hạng r trong tổng sửa lỗi chưa chuẩn hóa là

$$ E[w_r] = \frac{m(N-m)}{N(N-1)}\left(1-\sum_{s=r}^{N}\frac{1}{s}\right). $$

Mọi cặp có cùng xác suất đúng sai. Khi r là ảnh đúng ta cộng (r−1)/r, khi nó là ảnh sai ta trừ tổng 1/s trên các hạng sau. Đã liệt kê tất cả cách gán nhãn cho N từ 2 đến 10 để kiểm công thức. [Kết quả](nullrank.txt) sau khi chiếu bỏ hướng truy vấn và hướng tâm lớp thật cho cosine cùng sketch 0,89394 với nhãn thật và 0,79629 với tám lần hoán vị. Cosine giữa hai vector kỳ vọng chuẩn hóa là 0,99594, khác kỳ vọng của cosine.

Chênh lệch cùng sketch trừ bản vẽ cùng nguồn sau khi trừ đối chứng hoán vị còn 0,12815 [0,10333, 0,15565]. Cùng nguồn trừ khác nguồn cùng lớp còn 0,02770 [0,01633, 0,04218]. Cùng lớp khác nguồn trừ khác lớp còn 0,03452 [−0,00846, 0,07531]. Giữ cố định tám lần hoán vị trong bootstrap lớp. Mức lặp ban đầu phần lớn có thể xuất hiện do cấu trúc xếp hạng. Không diễn giải nó thành bằng chứng trực tiếp cho việc cần loại không gian con đặc trưng miền hoặc tái tạo prototype lớp. Chưa ước lượng độ bất định qua nhiều gallery.

## Đổi attention có thể chạm tới phần nào của hướng sửa lỗi?

[Thiết kế](tangent-plan.md) và [báo cáo](tangent.txt) trên 14.178 sketch. Gọi a là attention theo head h, v là value tại patch j, W là phép chiếu tuyến tính của head sang 512 chiều. Một thay đổi logit cùng dấu và biên độ tại j trên mọi head tạo hướng trước chuẩn hóa

$$J_j=\sum_h W_h a_{hj}(v_{hj}-\sum_i a_{hi}v_{hi}).$$

Tổng các cột bằng 0. Tính công thức đóng rồi chiếu vuông góc với truy vấn. Gram của 48 cột đầu có Cholesky xác định dương cho mọi trường hợp. Không lan truyền gradient qua CLIP. Chiếu hướng sửa lỗi đã loại truy vấn, tương phản lớp và kỳ vọng thứ hạng ngẫu nhiên vào span này. Năng lượng giữ được là 23,112% cho chính sketch và 21,495% cho bản vẽ cùng lớp khác nguồn. Trừ hiệu tương ứng dưới tám hoán vị nhãn cho chênh 1,715 điểm phần trăm [1,296, 2,112], dương ở 24 lớp và cùng dấu trên hai nửa. Đây là dấu hiệu có thông tin riêng ở không gian điều chỉnh attention. Nó không xác định chiều chỉnh, độ lớn hoặc mAP thu hồi được.

## Có thể dùng đồng thuận giữa các head để suy ra dấu?

[Tiêu chí đặt trước](vote-plan.md) yêu cầu log attention trung bình của 11 head khác chỉ ra chiều sửa lỗi tốt hơn chính head đó và đối chứng hoán vị giữ vị trí tương đối với tâm. Dùng vi phân giải tích, không cập nhật attention để chấm phương pháp. Tất cả hướng được đo trên chính sketch sau khi bỏ thành phần dọc truy vấn. Đích sửa lỗi đã loại hướng truy vấn, tương phản tâm lớp và kỳ vọng khi gán nhãn ngẫu nhiên. Các head cùng nhìn một ảnh và cùng dùng backbone nên không thể giả định chúng độc lập thống kê.

[Kết quả](vote.txt) sau khi trừ đối chứng nhãn giả cho cosine −0,04000 [−0,06208, −0,01797]. Hai nửa lần lượt −0,03706 và −0,04293. So với tự tăng logit theo log attention của chính head, chênh +0,00180 [−0,00885, +0,01159]. So với đối chứng hoán vị trong các nhóm có cùng vị trí tới tâm qua đối xứng lưới, chênh −0,02173 [−0,03556, −0,00858]. **Loại giả thuyết đồng thuận.** Dấu âm chưa xác nhận đảo dấu sẽ cải thiện AP. Không đảo dấu, không chỉnh nhiệt độ, không thêm nhánh. Đối chiếu công thức đóng và sai phân trung tâm trên 96 trường hợp số độc lập, sai số tương đối dưới 1e−8.

## Các ô phẳng có chỉ ra sai lệch tại ô có nét không?

[Thiết kế trước khi chạy](flatshift-plan.md) và [báo cáo](flatshift.txt). Gọi a là attention chuẩn hóa từng head và v là value. Trong nhóm ô R lấy độ lệch do chọn lọc

$$D_R=\sum_h W_h a_h(S)\sum_{j\in R}\left[\frac{a_{hj}}{a_h(R)}-\frac{1}{|R|}\right]v_{hj}.$$

S là nhóm có biến thiên pixel, F là phần còn lại. So sánh sau chiếu vuông góc với truy vấn trên 14.178 hàng có bản vẽ khác. Dùng cùng hệ số khối lượng S khi lấy R bằng S và F để giữ cố định trọng số giữa các head. Không mặc định F vô nghĩa. Mỗi ảnh được hoán vị một lần trong F theo nhóm vị trí đối xứng, cùng phép hoán vị cho 12 head. Đối chứng giữ nguyên các value và tổng attention mỗi nhóm, vì thế vẫn có thể mang nội dung riêng của sketch.

Cosine giữa D_S và D_F là 0,32197, cao hơn bản vẽ lại cùng nguồn 0,02842 [0,02435, 0,03270]. Đối chứng vị trí đạt 0,32366. Chênh thực trừ đối chứng −0,00169 [−0,00688, 0,00370]. Đối với hướng sửa thứ hạng đã hiệu chỉnh nhãn, −D_F đạt 0,06155, đối chứng đạt 0,05798. Chênh +0,00357 [0,00078, 0,00649]. Hai nửa cho +0,00341 và +0,00374. Các số này là cosine, không có đơn vị điểm mAP.

**Loại giả thuyết chuyển sai lệch giữa hai nhóm ô.** Có liên hệ nhỏ với hướng sửa thứ hạng, song cách ghép attention và value thực trong nhóm phẳng chưa vượt được đối chứng khi đo chuyển sang nhóm S. Khoảng 95% cố định hoán vị, gallery và các bản vẽ đã ghép. Chưa loại trừ thông tin toàn cục trong các ô phẳng. Không triển khai phép trừ D_F.

## Ô nào thật sự gây hại cho thứ hạng?

[Trần khi bỏ một ô](omit.txt) theo [kế hoạch](omit-plan.md). 14.179 truy vấn và 17.100 photo. Từ giá trị trung bình x của từng head, tác động chuẩn hóa khi bỏ ô j cho x mới bằng x + aⱼ(x − vⱼ)/(1 − aⱼ). Dùng chung địa chỉ cho mọi head, giữ nguyên encoder. Đã đối chiếu phép tính với bỏ trực tiếp và AP gốc. Chọn theo nhãn chỉ phục vụ phân tích.

| Cách chọn | mAP |
|---|---:|
| Gốc zero-data |69,159|
| Bỏ ô làm thay đổi góc nhiều nhất |66,554|
| Biết AP, chỉ xét ô phẳng hoặc giữ nguyên |69,378|
| Biết AP, chỉ xét ô có biến thiên hoặc giữ nguyên |72,121|
| Biết AP, xét cả 49 ô hoặc giữ nguyên |72,126|

[Đối chứng nguồn](source_choice.txt) và [kế hoạch](source_choice-plan.md). Chọn theo ảnh nguồn đạt 70,927, so với 70,965 khi lấy kỳ vọng trên một nguồn khác cùng lớp. Dùng tương phản với tâm ảnh sai đạt 71,140 và 71,200. Tương phản tâm các nguồn khác cùng lớp đạt 71,522. Loại giả thuyết chỉ cần khôi phục đúng instance là đủ cho phép chọn này.

Hiệu nguồn thật trừ kỳ vọng chọn một nguồn khác cùng lớp −0,039 [−0,108, +0,022]. Ưu thế của trung bình các nguồn khác so với nguồn thật +0,365 [0,255, 0,497]. Kết quả này chưa loại trừ ích lợi của chi tiết instance đối với mục tiêu khác như tìm đúng ảnh nguồn.

## Đổi tập đối thủ và chi phí giữ một quyết định cố định

[Thiết kế](competition-plan.md), [kết quả đầu](competition.txt), [kiểm tra ghép đúng số ảnh sai](matched_competition.txt). Chọn theo tương phản giữa các photo đúng trừ ảnh nguồn và tất cả photo sai đạt 71,544. Chọn theo tương phản giữa sketch đúng khác nguồn và sketch sai đạt 71,019. Mọi số trên đều dùng nhãn. Không có phương pháp hợp lệ nào ở đây vượt ngưỡng.

Gọi A(j) và B(j) là AP ở hai tập đối thủ khi bỏ ô j hoặc giữ nguyên với j=0. Với i tối ưu trên A và k tối ưu trên B, đo hai đại lượng.

$$R=\tfrac12[A(i)+B(k)-A(k)-B(i)],\qquad C=\tfrac12[A(i)+B(k)-\max_j(A(j)+B(j))].$$

R là phần mất do chuyển quyết định tối ưu sang nửa khác. C là phần mất ít nhất khi buộc cùng một quyết định trên cả hai, với hai nửa đồng xác suất. Theo định nghĩa 0 ≤ C ≤ R/2. Giữ nguyên mọi ảnh đúng, ghép chính xác số ảnh sai của từng nửa, tính trung bình ba lần chia theo từng truy vấn trước khi bootstrap 25 cụm lớp. Trên mỗi lần chia, ảnh sai ở hai nửa hợp lại cho đủ gallery.

| Điểm AP | Chia theo lớp sai | Chia ngẫu nhiên ảnh sai | Hiệu và khoảng 95% |
|---|---:|---:|---:|
| R |0,70535|0,00705|+0,69830 [0,46248, 0,98405]|
| C |0,15489|0,00175|+0,15314 [0,09729, 0,22534]|
| Mức tăng cực đại |2,60244|2,61699|−0,01455 [−0,06741, 0,04197]|

Cả 25 lớp đều tăng R và C. Quyết định được chọn theo AP nhạy với lớp đối thủ, trong khi phần bắt buộc phải trả để giữ một quyết định cố định nhỏ hơn nhiều. C chỉ áp dụng cho họ bỏ tối đa một vị trí ở đầu đọc của sketch và hai mục tiêu AP trên các gallery con. Không suy rộng thành trần cho mọi biểu diễn cố định hoặc AP trên gallery đầy đủ. Các tập con chỉ phục vụ phân tích. Không đổi evaluator, không dùng nhãn cho suy luận.

## Cùng nguồn, cùng lớp, đổi miền của hướng dẫn

[Thiết kế](paired_choice-plan.md) và [kết quả ghép cặp](paired_choice.txt). Chọn ô để bỏ hoặc giữ nguyên bằng hướng từ tâm các nguồn khác lớp đến tâm các nguồn cùng lớp, loại nguồn truy vấn. Gán đúng một phiếu cho mỗi nguồn. Mỗi ảnh được giữ nguyên trong gallery. Với 2.500 nguồn có cả hai miền, so sánh photo P, trung bình bản vẽ của từng nguồn S và một bản vẽ ngẫu nhiên mỗi nguồn U. Cả ba đều dùng nhãn thật, chỉ là chẩn đoán.

| So sánh | Đủ gallery | Hướng từ A, chấm B | Hướng từ B, chấm A |
|---|---:|---:|---:|
| P |71,521|71,368|71,763|
| S |71,017|70,853|71,258|
| U |71,012|70,853|71,255|
| P trừ S |+0,504|+0,514|+0,506|

Chênh P trừ S trên hai chiều gộp theo truy vấn +0,510 [0,285, 0,800], dương ở 25/25 lớp. S trừ U +0,002 [−0,029, 0,032]. Cộng cùng vector vào mọi embedding sau chuẩn hóa không thể thay đổi hiệu hai tâm. Nhân hiệu với cùng hệ số dương cũng giữ nguyên quyết định. Do đó trong họ quyết định này có thành phần lệch hướng phân biệt lớp giữa hai miền, ngay cả khi đã ghép nguồn và loại tịnh tiến. Chưa đủ để xác định texture, hình dạng, vị trí hay cơ chế alignment là nguyên nhân ban đầu. Một lần lấy U không kiểm tra hết độ biến động giữa các bản vẽ. Tách A/B theo chỉ số ảnh, chưa bảo đảm độc lập nội dung do ảnh trùng. Đây là phân tích phát triển trên Ext‑1.

Không coi 71,521 là kết quả phương pháp. Để đạt 71,39 bằng cách chọn 1 ô, cần thu được khoảng 94,5% mức tăng do tương phản P, hoặc 75,2% mức tăng tối đa so với 69,159. Chưa có căn cứ để suy ra hướng này từ một sketch đơn lẻ. Tạm loại việc chọn một ô để phát triển MVP.

## MLP11 có tạo ra phần lớn độ lệch hướng phân biệt lớp?

[Giả thuyết và tiêu chí](gap_site-plan.md), [bảng kiểm định](gap_site.txt). Chỉ thay trạng thái dùng để tính hướng tương phản. Cố định 50 lựa chọn, toàn bộ AP và phép chia A/B. Kiểm tra kết quả trạng thái sau MLP11 với phép ghép nguồn trước đó trên từng truy vấn. Gọi g là hiệu AP khi chọn bằng tương phản photo trừ AP khi chọn bằng tương phản sketch, lấy trung bình hai chiều tách đôi.

| Trạng thái | g trung bình | Khoảng bootstrap 95% |
|---|---:|---:|
| Trước MLP11 |0,557|[0,286, 0,885]|
| Chỉ thay K |0,519|[0,271, 0,819]|
| Chỉ thay V |0,566|[0,321, 0,867]|
| Sau MLP11 |0,510|[0,285, 0,800]|

Hiệu tổng −0,047 [−0,203, 0,078] gồm đóng góp K −0,038, V +0,009 và tương tác −0,018. Đại lượng kiểm tra g sau trừ hai lần g trước bằng −0,604 [−1,031, −0,250]. **Bác bỏ giả thuyết MLP11 tạo ra phần lớn chênh lệch đo được.** Các hướng từ trước MLP11 đã cho thấy hiệu ứng này. Không thể chỉ ra layer đầu tiên gây lệch hoặc kết luận đổi MLP11 trong chính encoder sẽ vô ích.

Các mô-đun trong `experiments.ext1_pair_replay` chạy trên Kaggle với cache Ext‑1 sau các kiểm tra trước. Thứ tự bổ sung là `flatshift`, `omit`, `competition`, `matched_competition`, `source_choice`, `paired_choice`, `gap_site`. Chạy `python -X utf8 -m experiments.ext1_pair_replay.verify` ở gốc worktree để kiểm tra các báo cáo đã lưu trên CPU. Các phép thử dùng nhãn chỉ phục vụ xác định cơ chế và khả năng bác bỏ giả thuyết. Chưa có MVP mới đủ điều kiện.

## Cùng nguồn, đổi miền đích của phép đo

[Thiết kế trước khi chạy](domain_swap-plan.md) và [báo cáo](domain_swap.txt). Đã phục hồi tiến trình và kiểm tra cả 14.179 × 2 × 3 lựa chọn trên gallery tham chiếu, AP từng hàng trùng khớp `paired_choice`. Trên các tập đích chẩn đoán mỗi nguồn một vector và bỏ nguồn truy vấn ở cả hai miền, đo lợi thế khi dùng hướng tương phản từ photo thay cho hướng từ trung bình sketch của từng nguồn.

| Miền đích | Hiệu điểm AP | Khoảng 95% |
|---|---:|---:|
| Photo |+0,498|[+0,267, +0,796]|
| Trung bình bản vẽ của từng nguồn |−0,105|[−0,247, +0,022]|
| Một bản vẽ mỗi nguồn |−0,088|[−0,227, +0,056]|

Tương tác giữa miền của hướng và miền đích là +0,603 [0,350, 0,926] khi so với trung bình sketch và +0,586 [0,356, 0,869] khi so với một sketch. Chênh lệch đầu dương trên 25/25 lớp. Hai khoảng cho hiệu trên miền sketch vẫn chứa 0. **Chưa đủ bằng chứng cho đảo dấu.** Lợi thế của hướng photo lớn hơn khi đo trên photo. Đích phụ chỉ là thống kê đối chứng ghép nguồn. Gallery benchmark giữ đủ mọi hàng.

## Ma trận chiếu cố định có khuếch đại phần lệch hơn phần chung?

[Thiết kế](amplify-plan.md), [kết quả](amplify.txt). H là nửa tổng, D là nửa hiệu hai hướng tương phản P và S. Với C là M chuyển vị nhân M chuẩn hóa theo trung bình đường chéo, đo tỷ số tổng tích chéo có C và không C của hai nửa nguồn theo lớp. M là đường chiếu một dịch chuyển chung sau LayerNorm qua W_V, W_O, phép trừ trung bình, gain và visual.proj. Tỷ số ở H bằng 2,001, ở D bằng 1,992. Hiệu D trừ H −0,009 [−0,087, +0,065]. Khi chuẩn hóa từng tương phản trước, hiệu −0,033 [−0,101, +0,031]. **Loại giải thích này.** Không có bằng chứng khuếch đại thiên lệch theo phép đo trên. C là hình học của trọng số, chưa đo hiệp phương sai thật của nhiễu token.

## Nhiều head ở cùng vị trí có giúp không?

[Đăng ký phép đo](head_pairs-plan.md), [kết quả](head_pairs.txt). Giữ sketch và cosine, ghép được 4.570.832 trường hợp ở dung sai 0,001 và 2.361.930 ở 0,0001. Trên sketch, phần tích chéo giữa head vượt kỳ vọng hoán vị địa chỉ trong từng nhóm đối xứng nhiều hơn bên photo. Hiệu hai chiều lần lượt +0,000454 [0,000091, 0,000828] và +0,000297 [0,000050, 0,000551]. Tuy nhiên nếu bỏ phần bình phương riêng từng head, tỷ lệ phân biệt đúng giảm từ 61,11% xuống 59,10% và từ 59,18% xuống 55,66%. Ở dung sai chặt hiệu −3,51 điểm phần trăm [−7,10, −0,41]. Loại cơ chế chỉ giữ tích chéo. Phép đo này dùng một đối chứng sai trùng điểm khi có đồng hạng nên số cặp hơi khác thí nghiệm trước.

## Kiểm tra khối lượng attention

[Thiết kế](occupancy-plan.md) và [báo cáo](occupancy.txt). Trên sketch, khi ghép tại cosine, thay từng value bằng trung bình của head chỉ giữ lại 0,000209 trong chênh lệch 0,001481 ở dung sai 0,001. Phần dư 0,000571 và tương tác 0,000702. Tại dung sai chặt ba thành phần lần lượt là 0,000164, 0,000378 và 0,000421. Tỷ lệ thắng khi dùng phương sai theo đúng xác suất chọn ô thay đổi −0,15 và +0,57 điểm phần trăm với cả hai khoảng chứa 0. Dùng riêng phần trung bình head làm giảm 3,64 và 1,75 điểm phần trăm. **Dừng cả hai giả thuyết.** Ưu thế của moment bậc hai trên các cặp được ghép chưa cho thấy cơ chế thuần attention hay nhu cầu thay đổi số mũ của attention. Đối chiếu lại số cặp, tổng chênh lệch và số lần thắng của T theo từng truy vấn với phép chạy head_pairs trước đó.

## Triệt tiêu dấu trong một ô

[Thiết kế](polarity-plan.md), [kết quả](polarity.txt). Khi ghép theo cosine ở dung sai 0,001 và 0,0001, chênh đúng trừ sai của tổng aᵢbᵢ bằng −0,000363 [−0,000513, −0,000221] và −0,000384 [−0,000507, −0,000262]. Dấu ngược dự đoán. Tỷ lệ thắng của tổng aᵢ² lần lượt giảm 4,59 và 6,37 điểm phần trăm so với tổng cᵢ². **Loại giả thuyết tách cực tính.** Không đổi dấu hoặc điều chỉnh trọng số để cứu thử nghiệm.

Lần chạy đầu dừng vì lỗi biến ở dòng in. Lần chạy đủ với lô 24 cho cùng số cặp và số thắng T như phép tham chiếu lô 32. Ba truy vấn cuối lệch tối đa 0,00001001 ở tổng chênh lệch T. Chạy lại chính lô cuối gồm 3 hàng như tham chiếu làm sai khác còn dưới 7e−16, giữ toàn bộ số thắng. Lưu cả hai kết quả. Báo cáo dùng ba hàng đã kiểm tra lại, vẫn tính đủ mọi query. `polarity_report.py` xác minh dữ liệu đầu vào, đồng nhất thức a² + b² − 2ab = c² cho mỗi cơ sở và đối chiếu từng truy vấn.

## Độ trùng năng lượng khi giữ moment bậc hai

[Thiết kế](signnull-plan.md), [kết quả](signnull.txt). Chọn photo có D thấp hơn thắng 49,23% [43,92%, 54,84%] ở dung sai 0,001 và 45,37% [40,33%, 50,86%] ở 0,0001 khi cố định sketch. Chênh log D của ảnh sai trừ ảnh đúng là −0,00161 và −0,01867. Trọng số bằng nhau cho mỗi sketch có cặp, số tương ứng 14.174 và 14.087. Đếm theo số cặp sẽ ra 52,94% và 52,32% vì có sketch ghép được nhiều hơn. Giữ đúng cách tính đã định trước. **Loại cơ chế này.** Lần đầu hết thời gian bridge, xác nhận không còn tiến trình và chưa có tệp trước khi chạy lại nguyên mã. Dùng `signnull.py` sau `head_pairs.py` và kiểm SHA bằng `signnull_report.py`.

## Độ lệch tương đối giảm nhờ thành phần nào?

[Thiết kế](route_site-plan.md) và [báo cáo](route_site.txt). Tách attention thành phần đều U, phần thay đổi chung C và phần riêng từng head H. Khi quy mỗi tương tác một nửa cho từng vế, H chiếm 14,33% năng lượng lệch và 16,31% năng lượng chung sau chiếu. Chênh −1,98 điểm phần trăm [−3,63, −0,26]. Sau khi chuẩn hóa mỗi tương phản lớp, chênh −1,19 [−2,74, +0,46]. Tỷ lệ lệch trên chung của cách đọc gốc giảm 0,0141 [0,0101, 0,0188] qua phép chiếu. Cả hai giả thuyết quy trách nhiệm chính cho H hay cho phép chiếu đều trượt. Tích chéo qua các nguồn giúp loại phần không tái lập giữa hai nửa, không đo được mọi nhiễu theo ảnh.

| Cách đọc sau chiếu | Năng lượng chung | Năng lượng lệch | Tỷ lệ lệch trên chung |
|---|---:|---:|---:|
| Đều u |0,17979|0,04426|0,24618|
| Attention trung bình m |0,38577|0,04993|0,12942|
| Attention riêng a |0,40175|0,04847|0,12065|

Phân rã bổ sung cho thấy thay u bằng a tăng phần chung +0,22196 [0,19946, 0,24426], thay đổi phần lệch +0,00421 [−0,00080, 0,00957]. Từ m sang a, phần chung tăng +0,01598, phần lệch giảm 0,00146. Giảm tỷ lệ không đủ để kết luận giảm độ lệch tuyệt đối. Dữ liệu ghép 2.500 nguồn có sketch. Kiểm tra lại từng chỉ số nguồn sau khi sửa lời gọi `torch.searchsorted`.

## Đối chứng thứ hạng trên toàn gallery

[Thiết kế](route_rank-plan.md) và [bảng theo truy vấn](route_rank.txt). Dùng `tf_sbir.metrics.evaluate_batch` cho mọi truy vấn. Lượt tính AP thủ công trên GPU dừng khi sai khác 5,48e−6 so với evaluator. Lượt chính thức dùng evaluator gốc cho mọi điều kiện, không dùng AP thủ công. Sai lệch AP tối đa ở aa so với bản lưu 2,39e−7, P@100 khớp. Ảnh nguồn dùng xếp hạng cosine ổn định, giữ cả photo trùng.

| Sketch, photo | mAP | P@100 | Nguồn trong top 10 (%) |
|---|---:|---:|---:|
| u,u |34,481|45,628|1,305|
| m,m |68,060|76,153|4,189|
| m,a |68,304|76,467|4,091|
| a,m |68,863|76,700|4,330|
| a,a |69,159|76,854|3,759|

Đổi m,m sang a,a tăng mAP +1,099 [0,218, 1,959], giảm top 10 nguồn −0,430 [−0,750, −0,109] điểm phần trăm. Tác động riêng trên sketch +0,855 [0,285, 1,483] mAP. Trên photo +0,296 [−0,327, 0,917]. Bác bỏ phát biểu mạnh về cải thiện độc lập trên cả hai miền. Tương tác của hai bên ở biên điểm +0,01247 [0,00996, 0,01510] nhưng ở mAP chỉ +0,051 [−0,199, 0,317].

## Ảnh nguồn thua đối thủ nào?

[Thiết kế](route_race-plan.md) và [báo cáo](route_race.txt). Dịch từ trung bình attention m sang attention riêng a ở cả hai miền làm số photo cùng lớp đứng trước ảnh nguồn tăng 7,61 [2,43, 12,38], số khác lớp đứng trước giảm 62,45 [17,22, 108,84]. Tính nửa phiếu cho đồng hạng vẫn cho cùng dấu. Sau khi trừ kỳ vọng chọn một nguồn khác cùng lớp, lợi thế riêng của nguồn thật giảm 0,247 [0,151, 0,344] điểm phần trăm ở MRR trong lớp, và 0,453 [0,189, 0,725] ở top 10 trong lớp. Phân rã thay số đứng trước ở hai nhóm theo trung bình hai thứ tự cho mức giảm 0,430 [0,179, 0,697] điểm phần trăm ở top 10 nguồn toàn gallery do cạnh tranh cùng lớp. Đóng góp khác lớp 0,000 [−0,109, 0,117]. Phép đo mô tả thay đổi thứ hạng, chưa gán nguyên nhân cho chi tiết hình ảnh cụ thể.

## Tập trung ở ảnh phổ biến sẵn hay ảnh mới được ưu tiên?

[Thiết kế](route_pop-plan.md) và [kết quả](route_pop.txt). Với mỗi lớp dùng các nguồn ở nửa kia để ước lượng tần suất mỗi photo vượt ảnh nguồn, cho mỗi nguồn một phiếu. Theo người đứng trước nguồn trong cùng lớp, nhóm 10% có tần suất cao nhất ở m,m chỉ giải thích 0,394 [−0,192, 0,918] lượt tăng ròng. Nhóm có mức tăng tần suất lớn nhất giải thích 6,351 [5,404, 7,250] trong 7,611 lượt tăng ròng. Mức vượt phân bổ đều 10% là 5,590 [4,993, 6,155], dương ở cả 25 lớp. Trên ảnh không thuộc các nguồn, mức vượt là 4,746 [4,229, 5,244]. 6,351 chia 7,611 là tỷ số hai tổng ròng. Trong 30,328 lượt thua mới, chỉ 7,017 thuộc nhóm này. Tần suất được ước lượng bằng nhãn ngoài mô hình. Chưa biết ảnh này làm AP theo lớp tốt lên hay kém đi.

## Hai vai trò của một photo trong mAP

[Thiết kế](route_cost-plan.md), [kết quả](route_cost.txt). Xác định 10% ảnh có tần suất vượt nguồn tăng mạnh nhất trong từng lớp từ nửa nguồn kia. Ở đây phân nhóm toàn bộ ảnh trong lớp, không trừ riêng mục tiêu như khi đếm đối thủ của nguồn. Khi đổi mm sang aa, nhóm này làm chi phí AP tăng 0,420 [0,301, 0,548] điểm ở vai trò ảnh sai, giảm 0,279 [0,189, 0,376] điểm ở vai trò ảnh đúng. Mỗi bảng dương hoặc âm đều phân rã đủ toàn bộ 1 − AP. Chia đều chi phí cho hai đầu của một cặp xếp sai cho hiệu ròng +0,071 [−0,017, 0,157]. Ở nhóm ngoài nguồn là +0,064 [−0,010, 0,139]. **Không có căn cứ hạ mức ưu tiên của nhóm này.** Đây là quy ước quy chi phí cho hai đầu của cặp, không phải hiệu ứng của một can thiệp. Nhóm có tần suất giảm mạnh nhất cho hiệu −0,359 [−0,485, −0,239] điểm. Chi phí cộng lại khớp từng truy vấn với mAP gốc ở sai lệch dưới 2,0e−7.

Để tái lập phần sau trên cache Kaggle chạy các module theo thứ tự `domain_swap`, `amplify`, `head_pairs`, `occupancy`, `polarity`, `polarity_tail`, `signnull`, `route_site`, `route_rank`, `route_race`, `route_pop`, `route_cost`. Dùng `python -X utf8 -m experiments.ext1_pair_replay.verify` tại worktree để dựng lại báo cáo từ kết quả đã lưu. Tất cả đối chứng dựa trên nhãn hoặc nửa nguồn khác chỉ dùng cho nghiên cứu, không đưa vào trích xuất đặc trưng.

## Thiên lệch cộng theo ảnh có giải thích được mất khả năng ghép nguồn?

[Thiết kế](assignment-plan.md) và [báo cáo](assignment.txt). Với hai sketch q,r của hai nguồn i,j cùng lớp, so tổng điểm ghép đúng với tổng ghép chéo. Hiệu chia hai bằng $(q-r)^\top(p_i-p_j)/2$. Mọi hằng số cộng theo truy vấn hoặc theo photo đều triệt tiêu. Tính tất cả 247.500 cặp nguồn có thứ tự, mỗi cặp nguồn cùng trọng số. AP gallery không tham gia vào phép đo này.

Khi thay attention trung bình m bằng phân bố riêng a ở cả hai miền, tỷ lệ thắng một chiều giảm 0,404 [0,135, 0,665] điểm phần trăm. Tỷ lệ ghép đúng cùng lớp giảm từ 71,540% xuống 71,136%, hiệu −0,404 [−0,739, −0,085]. Ở khác lớp tỷ lệ ghép thay đổi +0,046 [+0,017, +0,085]. **Bác bỏ giải thích thuần thiên lệch cộng.** Cùng lớp, tương tác aa − ma − am + mm là +0,391 [0,292, 0,493] điểm phần trăm. Thay riêng một phía gây giảm lớn hơn mức tăng tương tác bù lại. Kết quả không suy ra rằng giảm độ lệch tuyệt đối hay bỏ mọi thông điệp riêng head là lựa chọn hữu ích cho mAP.

## Vì sao có tương tác dương nhưng ghép nguồn lại kém đi?

[Thiết kế](arc-plan.md) và [kết quả](arc.txt). Đặt d = a − m, r = (m·d)m và t = d − r. Biên ghép đôi là một dạng song tuyến tính nên tách được thành chín hạng ứng với ba thành phần m,r,t mỗi phía. Các tổng theo cặp lớp trùng với `assignment` ở sai số tuyệt đối dưới 1e−8. Ở đây dùng đơn vị cosine, khác cột margin trong `assignment.txt` đã nhân 100.

| Thay đổi biên ghép | Cùng lớp | Khác lớp |
|---|---:|---:|
| mr + rm |−0,002654|−0,027656|
| mt + tm |−0,000141|+0,029866|
| tt |+0,001783|+0,014313|
| Toàn bộ tương tác, đã gồm tt |+0,001844|+0,013585|
| Tổng thay đổi |−0,000950|+0,015796|

Kiểm định 2tt trừ toàn bộ tương tác cho +0,001721 [0,001315, 0,002157] trong lớp và +0,015041 [0,012559, 0,018064] khác lớp. Hạng mt + tm ở khác lớp còn −0,001054 [−0,004172, 0,002115] khi quay chung t ở cả hai miền. Phép quay giữ tt theo đồng nhất thức. Chỉ một đối chứng xoay nên không ước lượng phân bố dưới mọi phép quay. Thành phần đổi hướng tương tác với m ở khác lớp nhiều hơn trong lớp. Không cộng trực tiếp tt vào cosine để truy hồi. Vì m và a cùng chuẩn, m·d = −||d||²/2. Thành phần r không phải nút điều chỉnh độc lập. Mọi công thức thử giữ nguyên t, xóa r và chuẩn hóa lại cần được kiểm tra về tính tương đương với chỉ nội suy góc.

## Cận trên cho họ bỏ một phần co hướng

[Thiết kế](cap-plan.md), [tính trên GPU](../../../experiments/ext1_pair_replay/cap.py), [kiểm thử độc lập](../../../experiments/ext1_pair_replay/check_cap.py), [kết quả](cap.txt). Gọi δ = 1 − m·a. Nếu giữ m, t và một tỷ lệ λ trong [0,1] của phần co r, ta thu được hướng của a + (1 − λ)δm. Vì vậy mọi lựa chọn theo từng ảnh đều nằm trên cung nối a với hướng của a + δm. Phạm vi này hẹp hơn cung nối m và a.

Với mỗi cặp cung, tích vô hướng hai điểm trên dây cung trước chuẩn hóa là tổ hợp lồi của bốn tích hai đầu. Gọi L và H là cực tiểu và cực đại của chúng. Mỗi dây có chuẩn nhỏ nhất ở trung điểm. Nếu u là tích của hai chuẩn nhỏ nhất, cosine nằm trong [min(L,L/u), max(H,H/u)]. Dùng biên trên cho ảnh đúng, biên dưới cho ảnh sai và nới mỗi đầu 1e−10. Những thao tác này chỉ có thể tăng hoặc giữ AP vì một lần đưa ảnh đúng vượt ảnh sai không làm giảm AP. Chia dây sketch thành tám đoạn, lấy cận cao nhất theo truy vấn. Mỗi photo được phép chọn riêng cho từng cặp. Quyền nhìn nhãn này chỉ dùng để tính cận.

| Phía được thay đổi | Cận trên mAP | Mức tăng tối đa so với aa |
|---|---:|---:|
| Sketch |69,1941|+0,0351|
| Photo |69,4118|+0,2528|
| Cả hai |69,4488|+0,2898|

Cận chung bao phủ AP gốc trên từng truy vấn, chênh tuyệt đối trung bình giữa đánh giá cosine double và evaluator lưu sẵn là 1,73e−7 AP. Kiểm tra độc lập 3.072 trường hợp, gồm điểm âm và đồng hạng. **Loại toàn bộ họ phép sửa này trên Ext‑1** vì ngay cả cận lạc quan vẫn dưới 71,39. Kết quả áp dụng cho cosine trên các vector đã lưu, không phải chứng minh dùng số học khoảng cho mọi hiện thực dấu phẩy động. Không suy rộng cho thay đổi value, thay attention khác hoặc toàn bộ phép biến đổi trong mặt phẳng m,a.

## Có thể thay đầu đọc bằng các hướng còn lại?

[Thiết kế](offdiag-plan.md) và [số liệu](offdiag.txt). Chỉ đo chẩn đoán, mỗi nguồn dùng trung bình các sketch sau khi trích xuất độc lập. Đọc cả 768 kênh value bằng từng hàng attention rồi bỏ hai hướng m, a. Phần ngoài hai hướng vẫn có biên lớp 0,05040 [0,04010, 0,06110], thấp hơn biên 0,33940 của a. Tỷ lệ ghép đúng nguồn trong lớp đạt 72,24%, giảm 8,88 [6,84, 10,82] điểm phần trăm so với a và giảm 2,13 [0,10, 4,14] so với đối chứng lấy trung bình theo vị trí đối xứng. **Loại hướng thay thế này.** Thước đo ghép theo trung bình nguồn khác với `assignment` so từng cặp sketch. Không dùng mức 81,12% ở đây làm mAP.

## Một hướng có đủ sau chuẩn hóa căn có dấu?

Đã kiểm tra [hạng một](root_rank-plan.md) và [phổ âm](root_psd-plan.md) trên cùng 14.179 sketch và 17.100 photo. Dùng lại cùng đầu vào và mã `bilinear.py` được lưu nguyên byte trong `ref_bilinear.py`, xác minh SHA của cả mã lẫn kết quả đối chứng. Hai lần chạy lần lượt là `root_rank.py` và `root_psd.py` trên Kaggle. Trên CPU có thể tái lập các [thống kê hạng một](root_rank.txt) và [thống kê phổ dương](root_psd.txt) bằng `verify`.

| Đối chứng | mAP | P@100 |
|---|---:|---:|
| Vector toàn ảnh áp căn có dấu, bình phương cosine |70,196|77,618|
| Chỉ hướng riêng lớn nhất của ma trận sketch |68,578|74,892|
| Toàn bộ ma trận sau căn có dấu |71,183|77,616|
| Chỉ giữ phổ dương |71,186|77,611|

Hướng đầu giữ 82,56% năng lượng bình phương. So với chỉ hướng đầu, ma trận đầy đủ tăng +2,606 [1,949, 3,307] mAP trên 24/25 lớp tính theo dấu. Cả 14.179 ma trận đều có trị riêng âm. Giữ phần âm làm thay đổi −0,003 [−0,009, +0,003] mAP. Phần dương ngoài hạng một giải thích hầu hết khoảng cách đến đối chứng một hướng. So với vector toàn ảnh, lợi thế bản đủ chỉ +0,988 [−0,222, +2,180] mAP. Không suy ra mọi biểu diễn một vector đều thua hoặc mỗi hướng riêng tương ứng một bộ phận vật thể. Bản phổ dương vẫn dưới 71,39. Không nâng đối chứng lên thành phương pháp.

Lượt float32 dừng ở kiểm tra độ dư 1e−4. Đã xác minh tính đối xứng, dùng phân rã float64 và kiểm tra lại, độ dư tối đa 1,89e−15. Sai lệch lớn nhất so với AP và P@100 đã lưu là 2,99e−7. Hai lần phân rã cho cùng thống kê phổ trong 1e−9. Không chỉnh số chiều hoặc ngưỡng mức trị riêng theo điểm số.

## Đối chứng giữ nguyên đáp ứng theo vector toàn ảnh

[Thiết kế](anchor-plan.md) và [kết quả](anchor.txt). Với A là ma trận sau căn có dấu, g là vector toàn ảnh đã biến đổi và chuẩn hóa, v = Ag, c = gᵀv. Cả 14.179 hàng đều có c dương, nhỏ nhất 0,359. Đối chứng B = vvᵀ/c giữ nguyên Bg = Ag. Khi đó R = A − B triệt tiêu g. Với mọi photo p, chênh điểm pᵀRp chỉ phụ thuộc vào hình chiếu của p trên không gian vuông góc g. C giữ B và phân tán đều trace của R trong không gian đó.

B đạt 70,389 mAP, hơn đối chứng chỉ lấy hướng riêng đầu 1,811 [1,368, 2,298]. A hơn B 0,794 [0,321, 1,259], hơn C 0,796 [0,324, 1,260], cả hai dương ở 20/25 lớp. Đây là bằng chứng về ích lợi của cấu trúc phương hướng ngoài g sau khi cố định Ag. Phần này chỉ giải thích 0,794 trong chênh lệch 2,606 của phép so với hướng riêng đầu. Không gán toàn bộ 2,606 cho số hướng. Mọi biến đổi trong đối chứng dùng từng ảnh độc lập, không ghép điểm để tạo phương pháp mới.
