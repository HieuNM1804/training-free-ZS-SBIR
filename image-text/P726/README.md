# P726–741 · Vì sao đổi tên chưa đủ để sửa lỗi trên sketch khó?

## Hai từ điển dùng trong hai thí nghiệm riêng

P726–730 dùng 601 tên. Chọn mô tả bằng mức tăng biên cosine giữa hai câu cùng tên so với đối thủ mạnh nhất chọn 156 câu sketch, 344 câu photo. So với câu ngắn, đổi cả hai phía trên mẫu khác nguồn làm mAP thay đổi −0,74 và +0,35 điểm. Chưa qua tiêu chí. [Điểm](results.csv) · [Tương quan](predictions.csv).

P727 dùng tham chiếu D tách riêng. Khi thay từng tên, AUC photo gần như giữ nguyên dù tỷ lệ thắng các tên cạnh tranh thay đổi. Trừ mức dịch điểm ước lượng trên tham chiếu không cải thiện nhất quán. P728 cho thấy khi thay câu, 200 ảnh sai mạnh nhất cũng thay đổi. Phần mất khi chọn lại nhóm này không dương theo định nghĩa. Trong truy hồi sketch thật, P729 tính phần AP mất của ảnh sai đứng trước mỗi ảnh đúng ở hạng r bằng 1/(rH), H là số ảnh đúng trong phạm vi chấm. Nếu H bằng 0, điểm mất là 1 và không quy cho ảnh nào. Trên mẫu khác nguồn Ext‑2, 50 truy vấn mất hết ảnh đúng ở top 200, 21 hồi phục. Phần mất ròng do nhóm chuyển trạng thái là 1,204 điểm, không phải 2,260 điểm do riêng chênh lệch tần suất H=0. [P727](results727.csv) · [P728](selection.csv) · [P729](loss729.csv) · [P730](transitions730.csv).

## Trần và lỗi chung

P731 tái lập trần [P406](../P406/README.md) trên từ điển 32.875. Cho phép nhìn nhãn để chọn một trong bốn cách đọc P376 chỉ đạt 79,26 và 80,35. P732 cho thấy 2.447 và 2.333 sketch có AP dưới 50% ở cả bốn cách đọc. Chúng chiếm 59,79% và 67,10% phần AP mất của P376. [Chi tiết](overlap732.csv). Không dùng chúng để định tuyến khi suy luận.

## P733–741 · Một sketch dễ nhầm với cùng lớp sai qua nhiều cách đọc

P733–735 dùng cache P630 và phần kiểm tra khác nguồn P720, 2.558 và 2.123 sketch. Mọi phép so dùng toàn bộ photo, kể cả bản trùng. Nhóm `other3` gồm 345 và 377 truy vấn có AP dưới 50% ở cả hai độ sâu theo ba cách đọc còn lại của P376. Hai cách đang so không tham gia chọn nhóm. Các cách đọc vẫn dùng chung backbone và nhóm này được chọn hậu kiểm. So với tích xác suất qua 32.875 từ, cosine trực tiếp trên cùng vector đổi AP@all −4,79 và −1,66 nhưng đổi AP@200 +4,19 và +8,17. Không suy rộng thành ưu thế chung của cosine. [Đối chứng](selectors735.csv).

P736 cố định 200 ảnh sai điểm cao nhất mỗi truy vấn. Xác suất lấy hai ảnh sai cùng lớp ở nhóm trên tăng từ 41,35% và 40,41% lên 69,63% và 67,07% khi đi qua text. P737 xóa riêng từ đứng đầu của sketch vẫn giữ 93,47% và 94,87% số ảnh sai đó, toàn mẫu mất 3,23 và 1,97 điểm. [Tập trung](concentration736.csv) · [Can thiệp](intervention737.csv).

P738 chia ngẫu nhiên từ điển, P739 giữ cùng một nửa cho mọi cặp từ gần nhất. Hai nửa P739 vẫn chọn trùng lớp sai nhiều nhất ở 47,97% và 56,50% truy vấn khó. Ghép các sketch khác nhau cùng lớp trong nhóm được 13,18% và 27,37%. Không dùng hai nửa để hợp điểm. Đối chứng không chứng minh độc lập ngữ nghĩa. [Chia ngẫu nhiên](disjoint738.csv) · [Giữ cặp gần nhất](disjoint739.csv).

P740 lấy riêng lớp sai đứng đầu về số lượng ở từng nửa rồi lấy trung bình hai phép đo thiệt hại. P741 đảo chiều, chọn lớp sai gây mất AP@all nhiều nhất bằng cosine trực tiếp. Khi đo qua text, lớp này gây mất thêm 12,39 [8,91, 16,33] và 8,72 [6,99, 10,50] điểm AP@all so với lớp sai lấy từ sketch khác cùng lớp. Trên phần kiểm tra tách nguồn là 12,60 và 8,75. Đây là độ trùng lỗi, không phải mức có thể thu hồi. [Đo thuận](loss740.csv) · [Đo ngược](reverse741.csv).

Bootstrap theo cụm lớp 10.000 lượt, seed 42. Các bảng nhãn chỉ dùng hậu kiểm. Tất cả là dữ liệu phát triển. Chưa có bằng chứng về nguồn gốc nhân quả của lỗi. Không chấm TU.

## P742–743 · Đối chứng hướng từ điển

[Thiết kế P742](plan742.md) · [P743](plan743.md) · [Số liệu](orientation.csv) · [Kiểm tra số học](verify742.csv).

Từ 32.875 vector chữ đã trừ tâm X, P743 đổi dấu 256 trục chính trong hệ riêng của XᵀX, cùng phép cho cả hai miền, seed 42. Hiệp phương sai giữa logit của mỗi cặp ảnh qua các từ được bảo toàn vì (XR)ᵀ(XR) = XᵀX. Sai số Frobenius tương đối 2,18e−9. Không chuẩn hóa lại từng dòng. Đối chứng khác đặt dãy xác suất cũ lên thứ hạng mới. Điều kiện sau chỉ giữ dãy xác suất, không khẳng định giữ hiệp phương sai logit.

|Đọc điểm trên mẫu|Ext‑1 @all|Ext‑2 @200|
|---|---:|---:|
|P376|76,95|74,47|
|Phản chiếu trục chính|24,15|26,06|
|Phản chiếu rồi giữ dãy xác suất|21,21|22,67|
|Cosine cùng vector ảnh|54,06|57,65|

Bằng chứng bác bỏ tính đủ của các moment đến bậc hai. Chưa phân lập nguyên nhân ngữ nghĩa, độ lệch, đuôi phân bố hay sự thưa của vector. Trong nhóm khó Ext‑2, so với đối chứng giữ dãy xác suất, chênh AP chỉ 0,15 [−6,21, 3,70]. Báo theo KD-SBIR trên CPU, các lượt GPU ban đầu chỉ dùng kiểm tra sai số. Tất cả kết quả ở đây dùng cache để phân tích, chưa phải kiểm chứng đường chạy một RGB độc lập.
