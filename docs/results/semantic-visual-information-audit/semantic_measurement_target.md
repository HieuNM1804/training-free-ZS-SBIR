# Dự báo đại lượng nào từ một sketch?

Một ảnh khác vật thể cùng lớp cho đủ bảy chênh lệch để tăng mAP khi đã biết nhãn. Danh tính ảnh đó lại được gán bằng hàm băm. Thực nghiệm này hỏi liệu các ảnh có một phần đáp ứng chung đủ ổn định để làm mục tiêu cho phép đo xuyên miền, và liệu có thể nhận ra phần ấy từ thông tin có thật khi truy hồi. Toàn bộ lượt chạy dùng seed 42, tám từ do từng sketch đề cử, cùng CLIP, bộ giải mã, gallery, split và hàm KD với [lượt trước](SEMANTIC_MEASUREMENT_RESULTS.md).

Với mỗi sketch, đo bảy chênh lệch trên toàn bộ 99 ảnh nguồn của các vật thể khác cùng lớp. Với một ảnh được rút đều từ 99 ảnh này, sai số bình phương kỳ vọng của một dự báo bằng phương sai giữa các ảnh cộng với sai số bình phương tới trung bình 99 ảnh. Kiểm tra đẳng thức từng sketch. Đại lượng thứ nhất vẫn tồn tại nếu được cung cấp đúng lớp. Tách các ảnh theo hàm băm ID công khai thành hai nửa độc lập về vật thể. So tần suất hai nửa đồng ý về dấu, khoảng cách giữa hai giá trị trung bình và khoảng cách khi thay một nửa bằng ảnh của lớp đối thủ đứng cao nhất. Khoảng cách và phương sai lấy trung bình trên bảy tọa độ. Kết quả phụ thuộc vào tám từ của sketch đang xét.

Để đo hệ quả cho retrieval, ứng viên thuộc nửa nào chỉ được chấm bằng thống kê ảnh từ nửa kia. Gallery chính thức giữ đủ ảnh. Đối chứng biết lớp dùng trung bình ảnh cùng lớp, tách cả ảnh nguồn của chính sketch khỏi phép tính. Chấm thêm điều kiện được cấp đúng một nửa chênh lệch giữa biên của chính sketch dưới template photo và trung bình của các vật thể khác cùng lớp. Đây là kiểm tra độ chính xác cần đạt. Hai điều kiện đều cần đáp án.

Ở điều kiện có thể triển khai, mỗi photo tự chọn một trong 601 tên qua CLIP. Lấy trung bình vector ảnh gốc trong từng nhóm cùng tên, giữ nguyên độ dài của trung bình để từng chênh lệch thật sự là kỳ vọng của chênh lệch từng ảnh. Chấm nhóm của tên đầu do sketch đề cử. Đối chứng xáo nhóm trong mỗi nửa bảo toàn đúng kích cỡ của mọi nhóm. Khi nhóm vắng mặt trong nửa tham chiếu, dùng Semantic Dot cho phần gallery tương ứng. Để tách lỗi gọi tên ở sketch khỏi lỗi nhóm ảnh, thêm điều kiện ưu đãi cấp tên CLIP đọc từ chính ảnh nguồn rồi tra cùng các nhóm.

Một kiểm tra khác giữ cố định tám nhóm ứng viên. So cách chọn nhóm gần sketch nhất bằng vector CLIP gốc, chỉ bằng các hướng sắp cung cấp, hoặc chỉ bằng phần vuông góc với các hướng đó. Các cách đều dùng khoảng cách Euclid tới trung bình nhóm và cùng hai biểu diễn sketch gốc/lật, không dò trọng số. Với cách sau, thay thành phần trung bình nhóm trong không gian bảy hiệu vector text photo không thể tự làm nhóm đó được chọn nếu các tên đề cử và phần vuông góc cố định. Đây là một tính chất đại số. Tính độc lập thống kê và ích lợi cho retrieval là các câu hỏi thực nghiệm. Cuối cùng, cho nhãn chọn hậu nghiệm một trong tám tên dùng chung cho hai nửa hoặc giữ nguyên baseline để đo trần của việc chọn đúng một tên trong tập này. Báo riêng các bộ chọn có thể đưa ra hai quyết định khác nhau cho hai nửa.

Giả thuyết về một mục tiêu tái lập yếu đi nếu hai nửa cùng lớp bất đồng nhiều như hai lớp đang cạnh tranh, hoặc cung cấp trung bình cùng lớp không cải thiện retrieval. Nếu trung bình có giá trị nhưng nhóm công khai đạt kết quả tương tự nhóm xáo, thiếu bằng chứng rằng dữ liệu không nhãn ước lượng được mục tiêu. Nếu phần vuông góc không vượt cả cách chọn thông thường và dùng lại bảy hướng, chưa có cơ sở đưa cơ chế chọn đó thành contribution. Trung bình nhóm là đối chứng có tiền lệ trong few-shot classification. [Prototypical Networks, NeurIPS 2017](https://proceedings.neurips.cc/paper/2017/hash/cb8da6767461f2812ae4290eac7cbc42-Abstract.html)

## Một phép đo tập thể hay bảy phép đo riêng?

Trước khi xem kết quả nhóm ở trên, đặt thêm một giả thuyết về chi phí và cơ chế. Bảy hiệu logit $m_j=\ell_0-\ell_j$ có chung cùng một từ đứng đầu. Trung bình $b=\frac{1}{7}\sum_jm_j$ đo riêng từ đó so với trung bình bảy đối thủ. Nhân với scale CLIP, đây là log tỷ số giữa xác suất của từ đầu và **trung bình nhân** bảy xác suất đối thủ, tính riêng cho từng lượt đọc ảnh. Sáu bậc tự do còn lại là $m-b\mathbf1$. Chúng chỉ chứa quan hệ giữa các từ đối thủ. Hai phần trực giao trong không gian bảy số đã chọn. Tỷ số giữa trung bình nhân hai nhóm là một *balance* trong phân tích dữ liệu thành phần. [Egozcue và Pawlowsky-Glahn, 2005](https://recerca.udg.edu/en/publications/groups-of-parts-and-their-balances-in-compositional-data-analysis/)

Với bảy hiệu ban đầu $x$ của sketch dưới prompt drawing và mục tiêu $y$ đo ở miền photo, tạo bốn điều kiện gồm $x$, $x+(\bar y-\bar x)\mathbf1$, $y-(\bar y-\bar x)\mathbf1$ và $y$. Điều kiện thứ hai chỉ nhận một số từ miền đích rồi giữ nguyên quan hệ giữa bảy đối thủ của sketch. Điều kiện thứ ba chỉ nhận phần quan hệ giữa các đối thủ rồi giữ mức tin vào từ đầu. So với một cách cũng chỉ nhận một số là chiếu gần nhất để áp đặt $\bar y$ trong không gian ảnh, cho các quan hệ còn lại tự thay đổi. Thêm đối chứng một số của riêng cặp từ đứng đầu và thứ hai từ đúng nguồn cung cấp các số. So sánh có nhãn dùng một ảnh đã chọn sẵn hoặc trung bình cùng lớp từ nửa khác. Điều kiện có thể dùng thật lấy chênh lệch từ chính sketch qua prompt photo, hoặc từ nhóm tên công khai đã xác định. Giữ nguyên seed, evaluator và mọi sketch.

Nếu phép đo một số tiến sát hoặc vượt mục tiêu trên cả hai split với thông tin đích, pilot thị giác có thể hỏi một câu về từ đứng đầu so với tập đối thủ rồi đo độ mạnh của câu trả lời. Nếu chỉ phần sáu hướng cho lợi ích, một dụng cụ chỉ đo độ tin vào tên đầu sẽ thiếu bằng chứng. Các phép đo dùng nhãn vẫn cần một bộ đọc không nhãn trước khi được coi là phương pháp.

## Thông tin để chọn một hồ sơ ảnh hoàn chỉnh

Sau khi thấy trần chọn một trong tám tên ở Ext-2, kiểm tra liệu chỉ cần một quyết định nhị phân nếu mỗi tên chỉ tới **cả một hồ sơ**. So ba cặp xếp hạng gồm hai tên đầu, baseline và tên đầu, baseline và tên thứ hai. Lựa chọn bắt buộc giữa hai phương án có đúng hai kết quả khả dĩ. Cho phép cả hai tên và giữ nguyên baseline tạo một lựa chọn ba phương án riêng. Với hai lựa chọn bắt buộc, mAP bằng AP thấp hơn trung bình cộng với tỷ lệ chọn đúng, tính trọng số theo độ chênh AP của hai phương án nhân với độ chênh trung bình. Điều này cho ngưỡng chính xác cần đạt +4 và +5 mà không giả định độ khó độc lập với mức ảnh hưởng.

Cùng hai hồ sơ đầu, để chính sketch, ảnh khác vật thể biết lớp, hoặc trung bình 99 vật thể khác cùng lớp trả lời từ nào mạnh hơn. Dùng câu trả lời đó để chọn hồ sơ. Dùng cả cách đọc của chính sketch qua prompt photo. Chấm các lựa chọn bằng đúng các metric theo query đã lưu. Việc một bộ chọn biết AP có dư địa không bảo đảm rằng dấu của một chênh lệch khái niệm thực sự chọn được thứ hạng tốt. Minh họa bằng sketch có ảnh hạng nhất sai, tên đầu trên sketch khác tên đầu của ảnh nguồn và được lợi khi biết tên mà ảnh nguồn đã chọn. Với mỗi split, lấy ca gần mức cải thiện AP trung vị trong các ca như vậy thuộc lớp riêng của split và ghi mẫu số của nhóm.

## Có thể chỉ hỏi một cặp trong bảy từ đối thủ?

Kết quả ablation cho thấy phần quan hệ giữa bảy đối thủ có giá trị. Nó chưa cho biết cần bao nhiêu lần đọc. Phép thử tiếp theo khóa đúng một cặp trong 21 cặp đối thủ, cùng một chênh lệch có dấu cho toàn gallery và cho hai lượt đọc sketch. Nếu đo hai từ $i,j$, chỉ điều chỉnh hai chênh lệch của chúng một lượng trái dấu bằng nhau để hiệu của chúng khớp với số đo. Cách điều chỉnh này tối thiểu hóa tổng bình phương thay đổi của bảy chênh lệch và giữ nguyên trung bình. Không chọn cặp nào chứa từ đứng đầu.

Chọn câu hỏi trước khi biết câu trả lời. Chia gallery không nhãn thành các nhóm theo từ có xác suất cao nhất. Với mỗi cặp ứng viên, ước lượng tần suất ảnh trong từng nhóm ủng hộ phía A. Giả định các nhóm có ảnh và thuộc tám tên của sketch có prior bằng nhau. Tính lượng thông tin tương hỗ giữa đáp án nhị phân và nhóm, rồi chọn cặp có lượng thông tin lớn nhất. Ở điều kiện chính, loại hai nhóm mang chính tên A hoặc B khỏi phép tính thông tin vì luật đặt tên đã ép các nhóm này chọn đúng phía. Đối chứng cho phép dùng cả hai nhóm. Khi còn dưới hai nhóm quan sát được, quy ước mọi câu hỏi đồng hạng, chọn theo thứ tự cặp trong danh sách CLIP. Một đối chứng nữa rút một cặp theo hàm băm seed 42 trên tám tên của chính sketch. Các điều kiện này cố định trước khi xem điểm. Lượng thông tin được tính theo bit; giá trị cung cấp cho bộ giải mã là một số thực.

Với nguồn ưu đãi, mỗi sketch dùng một trung bình cố định từ những vật thể cùng lớp ở nửa đối diện với ảnh nguồn của nó. Chấm **cả 21 câu hỏi** để biết trần của đúng cơ chế một phép đo, kể cả khi được phép giữ nguyên baseline. Chấm thêm trên gallery từ đó loại tất cả ảnh nguồn. Với bộ đọc có thể triển khai, lấy câu trả lời từ chính sketch dưới template photo, lấy trung bình hai lượt đọc rồi dùng đúng một số đó cho cả hai. Ghi tách biệt khả năng chọn câu hỏi và khả năng trả lời câu hỏi ấy. Nguyên lý chọn phép quan sát theo thông tin đã có tiền lệ; điểm retrieval và sự chuyển từ photo sang sketch cần đo riêng. [Houlsby và cộng sự, ICML 2014](https://proceedings.mlr.press/v32/houlsby14.pdf)

## Kết quả trên hai split Sketchy

Dùng đủ 14.179 sketch và 17.100 ảnh ở Ext-1, 12.694 sketch và 12.552 ảnh ở Ext-2. Dữ liệu được xử lý trên Kaggle L4, seed 42. Bộ giải mã, từ điển 601 tên và hai template khớp lượt trước. Hai metric KD của từng sketch tái hiện chính xác cho baseline và cho đối chứng dùng chính sketch dưới template photo.

**Các ảnh cùng lớp có một tín hiệu chung đo được.** Hai vật thể khác nhau cùng lớp đồng ý về dấu của các cặp từ trong 86,21% / 84,46% phép so. Lấy trung bình riêng trên hai nhóm vật thể rời nhau thì tỷ lệ đồng thuận lên 98,43% / 97,88%. Thay một nhóm bằng lớp đối thủ mạnh nhất của baseline đưa tỷ lệ xuống 64,21% / 63,35%. So chính sketch với hai trung bình để đoán lớp nào đúng qua khoảng cách ở bảy chênh lệch chỉ đạt 53,20% / 47,85% dưới prompt photo. Kết quả sau khi lấy trung bình đều theo vật thể rồi theo lớp là 53,34% / 47,65%.

Trong sai số bình phương của việc dùng sketch dự báo bảy chênh lệch của một ảnh cùng lớp rút ngẫu nhiên, 21,19% / 17,76% do thay đổi vật thể trong lớp. Phần còn lại là khoảng cách đến trung bình 99 vật thể. Tỷ lệ này phụ thuộc vào bộ đọc đang so và vào phép rút ảnh từ bộ đối chứng. [Mã và thiết kế](semantic_measurement_target.py) · [Hai metric theo từng sketch, thống kê đối chiếu các vật thể](measurement-class-targets-full-kd.zip)

| Ai xác định mục tiêu | Ext-1 mAP@all | Ext-1 P@100 | Ext-2 mAP@200 | Ext-2 P@200 |
|---|---:|---:|---:|---:|
| Semantic Dot | 75,34 | 77,10 | 72,67 | 71,10 |
| Nhóm ảnh do từ đầu tiên của sketch đề cử | 70,42 | 71,80 | 66,19 | 65,14 |
| Cùng kích thước nhóm, xáo danh tính ảnh | 60,45 | 58,83 | 56,23 | 56,05 |
| Sketch tự chọn một trong tám nhóm bằng vector ảnh CLIP đầy đủ | 67,42 | 70,29 | 62,32 | 61,58 |
| Sketch chọn nhóm bằng phần vuông góc bảy hướng cần dự báo | 66,62 | 69,34 | 61,60 | 60,94 |
| Được cấp từ công khai CLIP đọc trên **ảnh nguồn** | 80,37 | 83,63 | 78,43 | 77,25 |
| Được cung cấp nửa chênh lệch từ sketch tới trung bình vật thể khác cùng lớp | 80,79 | 83,96 | 78,74 | 77,26 |
| Được cấp đủ bảy chênh lệch của trung bình vật thể khác cùng lớp | 81,82 | 85,19 | 80,68 | 78,93 |

Hai hàng cuối dùng nhãn. Hàng đọc tên từ ảnh nguồn cần biết ảnh nào sinh ra sketch. Chỉ trong 40,66% / 34,26% truy vấn, tên công khai đứng đầu ở bản vẽ trùng với tên đứng đầu trên ảnh nguồn. Các nhóm ảnh có cấu trúc, vì xáo nhóm làm giảm thêm xấp xỉ 10 điểm mAP. Các lựa chọn độc lập đã thử đều thấp hơn baseline. Chưa chấm TU-Berlin.

### Biết độ mạnh của từ đầu hay biết quan hệ giữa các từ còn lại?

Tất cả nguồn đích trong bảng tiếp theo được cấp **trung bình các ảnh vật thể khác cùng lớp**, tách khỏi ảnh nguồn của sketch và khỏi nửa gallery được chấm. Các con số đo được lợi ích của thông tin ưu đãi.

| Thông tin nhận từ miền ảnh | Ext-1 mAP@all | Ext-1 P@100 | Ext-2 mAP@200 | Ext-2 P@200 |
|---|---:|---:|---:|---:|
| Một số cho từ đầu so với trung bình bảy đối thủ, giữ quan hệ giữa các đối thủ | 76,80 | 79,14 | 73,68 | 72,08 |
| Cũng một số đó, chiếu gần nhất trong không gian ảnh | 77,26 | 79,75 | 74,46 | 72,82 |
| Chỉ thay quan hệ giữa bảy đối thủ, bảo toàn độ chênh trung bình của từ đầu | **80,68** | **83,94** | **78,42** | **77,04** |
| Thay cả hai phần | 81,82 | 85,19 | 80,68 | 78,93 |

Phần quan hệ giữa các đối thủ tăng 5,34 / 5,74 điểm mAP so với Semantic Dot. Khoảng tin cậy bootstrap theo lớp là [4,19 · 6,53] / [3,40 · 8,20]. Một độ chênh trung bình của từ đầu chỉ tăng 1,45 / 1,01. Đối chứng dùng một ảnh khác vật thể cùng lớp thay cho trung bình lớp cho lợi ích 4,14 / 3,91 khi chỉ thay quan hệ giữa đối thủ. Mọi ràng buộc của các hàng này đều có nghiệm. Phân rã giữ cố định một tọa độ log-tỷ-số của mỗi lượt đọc. Tổng xác suất của tám từ và xác suất riêng của từ đứng đầu sau softmax vẫn có thể thay đổi. [Mã phân rã](semantic_measurement_balance.py) · [Kết quả và các thành phần theo từng sketch](measurement-balance-full-kd.zip)

### Một ví dụ về lỗi đề cử

Trong ví dụ Ext-2, sketch vẽ một con dơi nhìn trực diện với hai cánh xòe. CLIP xếp *cat* thứ nhất, *hamster* thứ hai và *bat (animal)* thứ tám. Ảnh nguồn được gọi đúng là *bat (animal)*. Ảnh hạng nhất của Semantic Dot thuộc lớp benchmark *mouse* và CLIP gọi nó là *hamster*. AP@200 của sketch là 13,05. Dùng nhóm ảnh do tên đầu tiên *cat* đề cử cho AP 64,11. Khi cấp đúng tên công khai đọc từ ảnh nguồn, AP lên 100. Ca này được chọn gần mức chênh AP trung vị trong 2.524 truy vấn ở lớp riêng Ext-2 có hạng nhất sai, tên nguồn khác tên sketch và việc cấp tên nguồn có lợi. Hình minh họa giải thích một lỗi cụ thể. [Xem sketch, ảnh nguồn và ảnh trả về](measurement-choice-sketchy_2-example.jpg)

Trên Ext-1, ví dụ cùng cách chọn là một bản vẽ đầu gà. Danh sách tám tên không chứa *chicken*. Sketch đề cử *human hand*, còn ảnh xếp đầu là một chiếc ô mà CLIP gọi là *plastic bag*. AP@all của baseline là 22,60 và P@100 là 0. Cấp tên *chicken* đọc từ ảnh nguồn cho AP 34,33, P@100 vẫn bằng 0. Đây là trường hợp cho thấy việc ngay lập tức lựa chọn giữa các từ đầu có thể bỏ sót cả cách gọi đúng và nhiều ảnh đúng hạng cao. [Xem ví dụ Ext-1](measurement-choice-sketchy_1-example.jpg)

Nếu chỉ chọn một trong hai hồ sơ tương ứng hai từ đầu, trần mAP khi biết AP của từng phương án là 75,84 / 75,75. Thêm tùy chọn giữ nguyên baseline nâng trần lên 78,56 / 77,81. Mức này vẫn thấp hơn ngưỡng +4 ở Ext-1. Khi quyền lựa chọn mở rộng đến bốn tên và baseline, trần là 80,61 / 81,35; với tám tên và baseline, trần là 83,03 / 84,79. Đây là trần của các xếp hạng cụ thể trong thí nghiệm. [Cách tính quyết định tốt nhất](semantic_target_decision.py) · [Lựa chọn, từng sketch và hai ví dụ ảnh](measurement-profile-choice-full-kd.zip)

## Đối chứng còn thiếu cho việc đọc các từ đối thủ cùng lúc

Giữ độ chênh trung bình của từ đầu so với bảy đối thủ. Chỉ trao phần quan hệ giữa các đối thủ cho cơ chế không nhãn đã có, dùng điểm của chính sketch qua template photo hoặc dùng nhóm ảnh tương ứng tên đầu của sketch. Đối chứng này đặt mốc cho khả năng đọc đồng thời các bằng chứng trên sketch. Chấm lại trên toàn bộ hai gallery chuẩn.

Đo riêng một điều kiện khả thi chỉ từ các điểm CLIP đã có trên ảnh nguyên. Với hai, bốn hoặc bảy đối thủ đầu trong danh sách, tính giá trị nhỏ nhất của hạng xấu nhất của chúng trên tất cả ảnh gallery. Đây là hạng tốt nhất mà **một ảnh thật bất kỳ** có thể đạt đồng thời cho cả nhóm. Tính thêm xác suất nhỏ nhất trong nhóm rồi lấy giá trị lớn nhất trên gallery. Gồm hai nửa rời nhau về ảnh để kiểm tra phụ thuộc vào một ảnh cá biệt. Các hạng và xác suất mô tả bằng chứng mà CLIP nhận thấy trên ảnh. Chúng không khẳng định tất cả vật thể thật sự xuất hiện trong cùng ảnh. Thí nghiệm chỉ dùng embedding ảnh nguyên và không thực hiện phép trộn đầu vào.

## Tách thông tin rò qua danh tính câu hỏi

Trần cao khi chọn hậu nghiệm một trong 21 cặp từ có thể đến từ chính danh tính cặp do nhãn chọn. Khóa kiểm tra sau khi có kết quả đầu. Tính lại đủ 21 phương án bằng câu trả lời không nhãn từ chính sketch, rồi đổi chéo cặp tối ưu và nguồn trả lời giữa hai ma trận. Một kiểm tra độc lập chọn cặp từ bằng AP trên nhóm ảnh nguồn khác vật thể, cùng nửa với ảnh nguồn của sketch. Nhóm đó không chứa những ảnh của nửa đối diện dùng để cung cấp câu trả lời trung bình cùng lớp. Sau khi chọn, giữ nguyên đúng một cặp cho cả gallery ảnh ngoài tập nguồn. Làm y hệt cho các câu trả lời của sketch. Mọi hàng có sử dụng AP để chọn cặp vẫn dùng nhãn thật. Điều kiện này chỉ tách việc chọn trên đúng những ảnh sau đó được chấm khỏi cơ chế mang bằng chứng của miền ảnh.

### Kết quả câu hỏi thích nghi

| Ai chọn một trong 21 cặp từ, ai trả lời | Ext-1 mAP@all | Ext-1 P@100 | Ext-2 mAP@200 | Ext-2 P@200 |
|---|---:|---:|---:|---:|
| Semantic Dot | 75,34 | 77,10 | 72,67 | 71,10 |
| Thông tin từ gallery chọn cặp, sketch trả lời | 75,06 | 76,81 | 72,41 | 70,92 |
| Cặp ngẫu nhiên, biết trung bình ảnh đúng lớp | 76,46 | 78,56 | 73,68 | 72,08 |
| Thông tin từ gallery chọn cặp, biết trung bình ảnh đúng lớp | 77,11 | 79,29 | 74,43 | 73,01 |
| Chọn cặp theo AP cao nhất trong 21 phương án trả lời bằng sketch | 78,21 | 80,96 | 78,97 | 75,92 |
| Chọn cặp theo AP khi biết trung bình đúng lớp, sau đó thay câu trả lời bằng điểm sketch | 75,50 | 77,38 | 73,18 | 71,45 |
| Chọn cặp theo AP và cung cấp trung bình ảnh đúng lớp | 82,25 | 85,64 | 84,90 | 81,29 |

Chọn cặp theo thông tin thay vì rút ngẫu nhiên tăng 0,65 [0,37 · 0,96] và 0,74 [0,05 · 1,42] mAP khi **đã cấp câu trả lời biết lớp**. Ngay trong điều kiện ưu đãi đó, kết quả chỉ hơn baseline 1,76 và 1,75 điểm. Mức tăng 6,91 / 12,23 ở hàng cuối sử dụng nhãn hai lần, cho cả lựa chọn và độ mạnh của câu trả lời. Khi giữ cặp mà hàng cuối đã chọn và thay câu trả lời bằng sketch, mức tăng chỉ còn 0,15 / 0,50. Nếu tối ưu lại từng cặp bằng AP ngay trên câu trả lời của sketch, riêng thông tin rò qua danh tính cặp tạo ra mức tăng 2,86 / 6,30. Không thể lấy kết quả cao ở hai hàng oracle làm điểm của một phép đọc đơn độc. [Mã chọn câu hỏi](semantic_rival_question.py) · [Mọi phương án thực tế cùng hai gallery](rival-question-full-kd.zip)

Khi chọn cặp bằng AP trên các ảnh nguồn khác vật thể rồi chỉ chấm trên ảnh ngoài toàn bộ tập nguồn, các tập dùng để chọn cặp, làm trung bình ảnh đúng lớp và chấm điểm đều rời nhau. Ở lượt này hai gallery chấm còn 14.600 / 10.452 ảnh. Baseline đạt 74,95 / 76,83 và 72,36 / 69,81. Cấp cả cặp theo AP và đáp án cùng lớp cho 81,37 / 84,93 và 81,97 / 79,53. Cùng lựa chọn đó, thay câu trả lời bằng chính sketch cho 75,14 / 77,17 và 73,13 / 70,57. Cơ chế chọn cặp bằng AP vẫn cần biết lớp truy vấn. [Mã đối chứng thông tin từ lựa chọn](semantic_rival_selection_control.py) · [Kết quả theo từng sketch](rival-selection-control-full-kd.zip)

Khi đọc cả bảy từ đối thủ bằng chính sketch qua template photo và giữ độ chênh trung bình của từ đầu, mAP / precision là 74,50 / 76,01 và 71,31 / 69,97. Nếu cung cấp quan hệ giữa các đối thủ từ nhóm ảnh do tên đầu của sketch đề cử, kết quả là 72,52 / 73,94 và 66,27 / 65,45. Cả hai mức đều thấp hơn Semantic Dot. Trên ảnh nguyên, hạng xấu nhất tốt nhất có thể của bảy từ có trung vị 23 ở cả hai split, so với 3 nếu chỉ xét hai từ. Có ít nhất một ảnh với cả bảy từ trong top 32 ở 60,58% / 60,92% truy vấn. Khi yêu cầu có một ảnh như vậy ở mỗi nửa gallery độc lập, tỷ lệ là 53,06% / 53,67%. [Mã và cách tính](semantic_rival_support.py) · [Biên khả thi và các đối chứng không nhãn](rival-support-full-kd.zip)

**Quyết định.** Dừng phương án dùng độ phân biệt của một câu hỏi trên gallery để đọc một cặp từ. Ứng viên kế tiếp là một lần đọc chung cho các đối thủ trong mỗi góc nhìn của sketch. MI-O ở CVPR 2023 đã có phần trộn ở đầu vào và tách tín hiệu ở đầu ra. Pilot ảnh thật đang chờ ý kiến cho cách can thiệp mới. Hiện chưa có mAP triển khai cho ứng viên đó, chưa có số chuyển giao TU-Berlin và chưa commit. [Nguyên lý, giới hạn thông tin và đối chứng gần nhất](RIVAL_EVIDENCE_PROPOSAL.md)
