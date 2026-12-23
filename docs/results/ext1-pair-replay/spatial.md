# Tọa độ giúp ghép đúng nguồn nhưng chưa cho thấy lợi ích theo lớp

[Thiết kế](spatial-plan.md) · [Mã](../../../experiments/ext1_pair_replay/spatial.py) · [Số liệu](spatial.txt) · [Từng truy vấn](spatial.npz). Nhánh `research/sketch-principal-transport`, nền `e04f01ef40504c31c564b8cfdf6853175ac83488`, Kaggle T4. Chẩn đoán trên Sketchy Ext‑1 gồm 14.179 sketch, 17.100 photo. Không dùng seen, biến đổi ảnh hay thay đổi checkpoint.

Ở mỗi head lấy tương quan giữa tọa độ và V sau khi trừ trung bình V theo attention trong head. Chiếu hai hàng tọa độ lên tiếp diện của hướng toàn ảnh và chuẩn hóa Frobenius. Tín hiệu R này có tổng thông điệp trước nhân tọa độ bằng 0. Vì vậy phép đọc cộng 49 thông điệp mất R theo nghĩa đại số. Một phần thông tin về vị trí vẫn có thể đã được mã hóa ở các kênh khác.

| Biểu diễn | Ghép đúng hai nguồn cùng lớp, % | Phân biệt đúng lớp cùng cosine ±0,001, % |
|---|---:|---:|
| Toàn ảnh |71,136|Mốc ghép|
| M, moment vị trí của toàn thông điệp |77,669|51,190|
| B, giữ V trung bình của mỗi head |70,170|51,193|
| R, tương quan trong head |77,411|51,152|
| Gram của R, bỏ hướng trục |66,209|49,078|

R hơn toàn ảnh 6,276 [2,943, 9,429] điểm phần trăm, hơn B 7,242 [4,130, 10,428]. Khi ghép đúng nguồn theo cùng cosine ±0,001, R thắng 70,385% [66,317, 74,314] trên 1.793 đối chiếu. Dung sai 0,0001 chỉ còn 31 đối chiếu. Tỷ lệ nhận đúng lớp với photo khác nguồn là 51,152% [49,335, 53,117] trên 4.565.460 đối chiếu và 50,912% [49,277, 52,685] trên 2.359.346 đối chiếu. Lấy trung bình mỗi sketch trước bootstrap 25 lớp. R không thắng B ổn định về lớp, loại khỏi MVP. Đây là độ chính xác ghép cặp, không phải mAP.

## Hai nguồn biến thiên khác nhau

[Thiết kế](replicate-plan.md) · [Số liệu](replicate.txt) · [Mã](../../../experiments/ext1_pair_replay/replicate.py). Trên 2.499 nguồn có từ hai bản vẽ, lấy trung bình cosine cùng nguồn D, hai nguồn khác nhau cùng lớp W, và khác lớp O. Ở phía sketch luôn dùng hai bản vẽ khác nhau. Trung bình đều giữa các nguồn trong mỗi lớp rồi đều giữa các lớp. Toàn bộ gallery vẫn nguyên vẹn cho đánh giá. Dữ liệu không xác nhận danh tính người vẽ nên không quy biến thiên cho người vẽ cụ thể.

| Đại lượng | Toàn ảnh | R | R trừ toàn ảnh và khoảng 95% |
|---|---:|---:|---:|
| D−W, sketch với sketch |0,0766|0,1736|+0,0970 [0,0703, 0,1243]|
| D−W, sketch với photo |0,0341|0,0648|+0,0307 [0,0117, 0,0495]|
| W−O, sketch với sketch |0,3920|0,0932|−0,2987 [−0,3349, −0,2636]|
| W−O, sketch với photo |0,3394|0,0277|−0,3118 [−0,3458, −0,2771]|
| W−O, photo với photo |0,4730|0,0617|−0,4114 [−0,4536, −0,3729]|

Độ tương phản lớp giữa hai miền chia trung bình nhân hai độ tương phản nội miền giảm từ 0,788 xuống 0,365. Khoảng cách lớp nhỏ đi ngay trong từng miền và hai miền cũng kém đồng hướng hơn theo đại lượng này. Hình học theo nguồn mạnh lên về giá trị tuyệt đối. B có biên theo nguồn cao hơn R nhưng thua R về tần suất ghép đúng. So sánh trung bình chưa đủ để suy ra thứ hạng. Kết quả giới hạn ở cách đọc tọa độ tuyến tính cố định này.

## Biến thiên của lợi ích khi chuyển sang moment bậc hai

[Phân rã đã đặt trước](repeat_gain-plan.md) · [Số liệu](repeat_gain.txt) · [Đối chứng năng lượng](spectrum_gain-plan.md) · [Kết quả](spectrum_gain.txt). Các số liệu là phân tích CPU trên kết quả Ext‑1 đã lưu. h là AP của moment A trừ AP vector toàn ảnh g sau căn có dấu, cùng photo. Trung bình chính thức của h là +0,988 [−0,222, 2,180] điểm. Lấy trung bình đều theo lớp và theo 2.499 nguồn có bản vẽ lại cho +0,951 [−0,295, 2,178].

Trong tổng biến thiên của h, khác biệt giữa bản vẽ cùng nguồn chiếm 85,21% [80,26, 90,79], nguồn trong lớp chiếm 2,00% [0,25, 3,92], lớp chiếm 12,79% [7,11, 18,23]. Cùng cách đo cho mức mất AP ban đầu là 58,98%, 23,34%, 17,69%. Đây là các phần phương sai, không phải tỷ lệ mAP mất.

Trên 35.852 cặp bản vẽ cùng nguồn, bản có nhiều năng lượng ngoài trục chính hơn có h cao hơn 1,234 [0,842, 1,639] điểm và thắng 54,91% [53,53, 56,33] theo h. AP tuyệt đối của A giảm 5,286 [−6,829, −3,659] điểm, AP của g giảm 6,520 [−8,246, −4,771] điểm. Bác bỏ tiêu chí năng lượng tự nó báo hiệu bản vẽ tốt hơn cho A. Khác biệt tương đối có thể xuất hiện do g giảm mạnh hơn trên bản vẽ khó.

## Kiểm soát độ khó và giới hạn do AP gần trần

[Thiết kế khóa trước](difficulty-plan.md) · [Kết quả](difficulty.txt) · [Mã CPU](../../../experiments/ext1_pair_replay/difficulty_report.py). Ghép các bản vẽ cùng nguồn sao cho chênh lệch AP của hai cách đọc trước căn có dấu không vượt 1 điểm ở cả hai cách. Còn 4.592 cặp từ 1.311 nguồn thuộc đủ 25 lớp. Lợi thế h của bản có nhiều năng lượng ngoài trục chính hơn còn 0,302 [−0,326, 1,052] điểm, tỷ lệ thuận dấu 51,73% [46,74, 57,50]. Cửa sổ 0,5 và 2 điểm cho hiệu tương ứng 0,089 [−0,254, 0,407] và 0,283 [−0,027, 0,577]. Chưa có bằng chứng vượt cách giải thích theo độ khó chung. Trong mẫu ghép 1 điểm, 93,18% cặp có AP trung bình của hai cách đọc trên 0,75. Chỉ 34 cặp trong khoảng từ 0,25 đến 0,75. Không suy rộng kết quả sang nhóm khó. Không dùng độ lớn phổ để chọn hoặc đổi trọng số truy hồi.

## Cùng nguồn có lặp lại cùng lỗi không?

[Thiết kế](rival_shape-plan.md) · [Kết quả](rival_shape.txt) · [Mã CPU](../../../experiments/ext1_pair_replay/rival_shape_report.py). Trên 2.499 nguồn có từ hai bản vẽ, lớp sai gây mất AP nhiều nhất trùng nhau 46,17% với hai sketch cùng nguồn và 40,62% với hai sketch khác nguồn cùng lớp. Chênh lệch +5,55 điểm phần trăm [4,11, 7,01]. Khoảng cách bình phương giữa hai vector căn của tỷ trọng chi phí theo lớp sai giảm từ 0,35340 xuống 0,28758, hiệu −0,06582 [−0,08194, −0,05025]. Đại lượng này bằng hai lần bình phương khoảng cách Hellinger theo quy ước có hệ số 1/√2. Nguồn ảnh để lại dấu hiệu đo được trong cấu trúc lỗi, nhưng dự đoán một đối thủ duy nhất từ nguồn thường sai.

Trong khoảng cách chưa chuẩn hóa giữa các bản vẽ cùng nguồn, phần do thành phần lớp sai bằng 47,79% [40,09%, 55,89%]. Cận dưới không vượt 50%. Chưa đủ bằng chứng cho rằng đổi thành phần lớp sai chi phối biến thiên. Đây là tỷ số năng lượng trong phép phân rã khoảng cách, không đo trực tiếp phần mAP có thể phục hồi. Hai đối chứng thay V riêng từng miền cũng có khoảng tin cậy chứa 50%.
