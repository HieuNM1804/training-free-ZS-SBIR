# Tín hiệu không gian và nguồn gốc của độ lệch hướng

**Kết luận.** Trong phần đọc đều của 49 patch, các thông điệp do MLP ghi có đóng góp âm lớn nhất vào chênh lệch biên hướng trung bình lớp. Nhưng cũng chính đường này mang 32,58% biên phân lớp của toàn bộ sketch. Không nhóm nào trong bảy nhóm vượt cả hai điều kiện đồng thời đã khóa. Các dấu hiệu này không đủ để đề nghị xóa màu, bias hay MLP.

## 1. Từ đầu vào đến thông điệp cuối

Giữ nguyên forward trên ảnh thật. Tách phần đọc đều $U$ của [đầu đọc cuối](readout.md) bằng cách khai triển residual stream tại các mẫu số LayerNorm đã có. Mỗi nhánh attention hoặc MLP được ghi thành đáp ứng ở đầu vào hằng bằng bias của LayerNorm và phần còn lại. Đây là quy ước phân rã tại một điểm, có thể chịu ảnh hưởng của cách chọn gốc. [Giao thức](origins-protocol.md) và [mã trích](../../../experiments/ext1_visual_error_audit/origins.py) mô tả chi tiết.

| Nhóm trong U | Đóng góp vào chênh biên hướng | Tỷ trọng biên lớp của sketch | Tỷ trọng biên ở cặp đảo | Chênh tỷ trọng [khoảng đồng thời], điểm % |
|---|---:|---:|---:|---:|
| Màu RGB trung bình từng ô | −0,00394 | −0,04% | 6,98% | +7,02 [−29,30, +36,27] |
| Biến thiên màu trong ô | −0,00032 | −0,02% | 0,05% | +0,07 [−0,22, +0,46] |
| Vị trí | +0,00036 | 0,02% | −3,96% | −3,98 [−14,12, +3,63] |
| Hằng trong residual | −0,00134 | −0,48% | −50,20% | −49,72 [−170,66, +71,10] |
| Attention phụ thuộc ảnh | +0,02474 | −0,15% | 41,17% | +41,32 [−48,32, +142,82] |
| MLP phụ thuộc ảnh | −0,10520 | 32,58% | 104,77% | +72,19 [−27,59, +179,73] |
| Bias LayerNorm cuối trước khi đọc | +0,00049 | 0,40% | −38,62% | −39,02 [−76,54, −4,60] |

Cột hướng so sánh trung bình lớp sketch với trung bình lớp photo ở hai nửa nguồn và dùng 14.600 photo ngoài danh sách nguồn làm tham chiếu. Các tỷ trọng còn lại chia cho biên tương ứng của toàn mô hình, tính trên toàn gallery 17.100 ảnh. Tổng chênh lệch hướng trong bảng là −0,08521. Tổng tỷ phần biên lớp và biên ở cặp đảo lần lượt là 32,31% và 60,18%. Một hạng có thể âm hoặc trên 100% vì các vector bù trừ nhau. Đây là tỷ trọng có dấu của cosine. Không thể đọc 104,77% thành tỷ lệ lỗi có thể sửa.

Khoảng Bonferroni cho 14 kiểm tra dùng 50.000 lượt bootstrap, seed 42. Riêng MLP, chênh tỷ trọng có khoảng 95% đơn lẻ [+4,79, +143,41] nhưng khoảng đồng thời chứa 0. Phần hướng của MLP âm ngay cả sau hiệu chỉnh [−0,11902, −0,08229]. Phần hướng của attention dương [+0,01375, +0,03324]. Đọc từng tầng trong [bảng bổ sung](origins-layers.csv) chỉ phục vụ mô tả. Các kênh đầu vào được đo qua **đường cộng trực tiếp**. Màu và vị trí còn tác động gián tiếp qua 11 block nên không thể kết luận chúng không quan trọng.

## 2. Thay đổi quy ước phân bổ ở từng ảnh nguồn

Các trung bình lớp không cho biết mỗi hướng có vai trò gì trong từng cặp. Ở phép kiểm tra phụ sau khi xếp hạng, xét q là vector sketch, y là vector photo nguồn, cả hai chuẩn 1. Chiếu chênh lệch của từng thành phần lên không gian vuông góc với $m=(q+y)/\|q+y\|$. Phần dọc theo m triệt tiêu khi cộng lại do $(q-y)^\top(q+y)=0$. Nhờ vậy tổng đóng góp không đổi cho từng truy vấn và mọi cặp photo. Xem [đồng nhất thức và giới hạn](chord-protocol.md).

| Thành phần | Thay đổi biên phân lớp sau chiếu [95%] | Thay đổi biên sai trừ đúng ở cặp đảo sau chiếu [95%] |
|---|---:|---:|
| Màu trung bình trong U | −0,00029 [−0,00752, +0,00741] | +0,00211 [−0,00155, +0,00542] |
| Attention trong U | −0,03086 [−0,04481, −0,01880] | +0,00912 [+0,00332, +0,01649] |
| MLP trong U | −0,04119 [−0,06233, −0,02254] | +0,04522 [+0,03402, +0,05851] |
| Ưu tiên vị trí chung S | −0,05499 [−0,07541, −0,03771] | +0,04336 [+0,03294, +0,05575] |
| Ưu tiên riêng của head H | −0,00850 [−0,01471, −0,00244] | +0,01529 [+0,01262, +0,01809] |

Bảng trích 5/9 hạng. [Bảng đủ](chord.csv) gồm trước và sau chiếu. Chênh lệch biên phân lớp sketch trừ nguồn là −0,12505, chênh lệch biên sai trừ đúng trên cặp đảo là +0,10702. Mức +0,04522 của MLP và +0,04336 của S là giá trị trên hai đường truyền khác nhau, chưa có căn cứ xếp thứ tự quan trọng của chúng. Ở đây không dùng số liệu theo lớp để xóa nhóm.

**Độ nhạy đáng lưu ý.** Với từng cặp sketch–nguồn, trước khi chiếu, hạng attention của U có đóng góp vào chênh biên lớp +0,02414. Sau chiếu là −0,03086. Hạng MLP vẫn âm nhưng từ −0,12185 về −0,04119. Dấu của một hạng có thể phụ thuộc vào cách chia phần triệt tiêu giữa các vector, dù tổng luôn đúng. Do đó không thể quy nguyên nhân duy nhất cho một họ block.

## 3. Kiểm chứng

[RepDecompose](https://arxiv.org/abs/2406.01583) cung cấp cách nhìn tuyến tính qua các phép biến đổi trên residual stream. [Vision Transformers Need Registers](https://arxiv.org/abs/2309.16588) và [Vision Transformers Don't Need Trained Registers](https://arxiv.org/abs/2506.08010) là lý do cần phân biệt vùng ít thông tin với tín hiệu xử lý nội bộ. Chưa có phép đo nào ở đây khẳng định outlier của các backbone đó cũng là nguyên nhân lỗi của ViT-B/32.

Hai lượt chạy riêng trên Kaggle 2 × Tesla T4, nhánh research/uniform-write-origins, đúng 14.179 sketch, không xóa bất kỳ bản trùng nào. Tái lập U sai số tọa độ lớn nhất 8,09 × 10⁻⁸. Trên 5.000 mẫu bootstrap đầu, chênh lệch so với phân rã cũ dưới 2,01 × 10⁻⁹ về biên hướng và 1,98 × 10⁻⁶ điểm phần trăm về tỷ trọng. Phần dọc theo m triệt tiêu với sai số tối đa dưới 4,73 × 10⁻⁸ trên các tương phản. Mọi kết quả là thăm dò Ext‑1. Khoảng 95% ở phần 2 không hiệu chỉnh đa kiểm định.

[Phân bổ theo nhóm](origins.csv) · [Đối chiếu tại từng ảnh nguồn](chord.csv) · [Bản kê lần 1](results/origins.json) · [Bản kê lần 2](results/chord.json) · [Tính lại trên CPU](../../../experiments/ext1_visual_error_audit/origins_report.py) · [Kiểm tra phép chiếu](../../../experiments/ext1_visual_error_audit/chord_report.py)
