# Nhóm photo tự chọn lại từ nào?

[Giao thức 7754b8f8](SELF_NAMING_PROTOCOL.md) · [Mã ce01c242](patchstudy/self_naming.py) · [Ext-1](patchstudy/self_naming_1.json) · [Ext-2](patchstudy/self_naming_2.json)

**Ở k=200, hai tập từ cố định tự có 64 và 42 mục.** Mọi từ đi tới một điểm cố định trong tối đa 4 và 3 bước. Cả 106 lượt từ đều từng đứng đầu ít nhất một photo riêng lẻ. Dùng danh sách này cho photo độc lập vượt FP +11,95 [7,51, 16,68] và +10,84 [5,94, 15,78]. Tuy nhiên, thấp hơn phổ biến sau gộp ở Ext-1 và thấp hơn khi giữ tất cả tên được gọi trên cả hai split. Không đạt tiêu chí cho cơ chế cạnh tranh.

| Cách chọn | Toàn Ext-1 | Toàn Ext-2 | Chéo Ext-1 | Chéo Ext-2 |
|---|---:|---:|---:|---:|
| FP | 69,16 | 64,69 | 69,20 | 63,31 |
| P376 | 76,44 | 75,32 | 76,47 | 74,68 |
| QG có gộp ảnh ở đích | 84,05 | 77,65 | 84,44 | 77,62 |
| Điểm bất động | 81,11 | 75,53 | 80,63 | 71,44 |
| Chỉ theo trung bình trên nhóm của chính từ | 77,90 | 64,58 | 73,27 | 58,10 |
| Phổ biến trước gộp, cùng kích thước | 75,81 | 62,67 | 74,79 | 58,04 |
| Phổ biến sau gộp, cùng kích thước | 82,86 | 72,90 | 79,10 | 60,32 |
| Phổ biến sau gộp, 64 từ | 82,86 | 75,54 | 83,16 | 75,99 |
| Hợp các từ được gọi, kích thước khác | 81,22 | 76,23 | 81,57 | 76,01 |

So với chỉ theo trung bình trên nhóm, chênh +3,21 [−1,43, 9,75] và +10,95 [−0,74, 24,42]. So với cùng số từ phổ biến sau gộp, −1,75 [−3,38, −0,50] và +2,63 [−2,60, 10,06]. Thay k=100 cho 122 / 65 từ và 81,26 / 75,69 điểm. Ở k=400 còn 42 / 26 từ và 80,50 / 70,37 điểm. Mọi phép so bằng cùng số từ tùy k có trong JSON.

Ở hai nửa chéo, danh sách lần lượt có 38 và 41 mục (giao 33, hợp 46), 28 và 26 mục (giao 25, hợp 29). Dù hai danh sách Ext-2 rất giống nhau, AP lớp door của phương pháp thấp hơn đối chứng phổ biến 64 từ khoảng 67 điểm, tree thấp hơn khoảng 36. Toàn gallery giữ được từ đóng góp tổng điểm mạnh nhất ở 81,72% / 86,84% lượt. Giữ hợp các từ được gọi thay vì chỉ lấy điểm cố định dùng 180 / 121 từ trên toàn gallery và 118–129 / 77 từ ở các nửa. Chênh lệch với tập lớn bị lẫn tác động số từ.

## Giới hạn và tái lập

Đây là cách rút danh sách từ bằng cực đại luân phiên. Chưa có chứng cứ nhóm k ảnh tối đa hóa riêng xác suất một từ cũng tối ưu khả năng phân biệt từ đó với mọi đối thủ. [Semantic Category Discovery](https://arxiv.org/pdf/2304.02364) sử dụng gom cụm ảnh và bỏ phiếu tên. Việc không dùng số lớp và không cần K-means ở đây là khác biệt thiết kế. Chưa khẳng định đóng góp độc lập.

Nhánh research/sketch-self-naming, A100-SXM4-40GB qua training-free.ipynb. [Chuẩn bị và chấm](LEXICAL_TRANSFER_RESULTS.md), chạy self_naming.py. Chấm trên GPU với khối 2.048 từ, 512 sketch độc lập. Chỉ các đối chứng dùng đồ thị 200 láng giềng của photo. Khoảng 95% ghép theo lớp 10.000 lần, chưa hiệu chỉnh nhiều lần thử. by_class chứa số lượng và AP theo thứ tự điểm bất động, FP, P376, QG, trung bình trên nhóm, phổ biến sau gộp cùng kích thước và phổ biến 64. Hai split dùng phát triển. Chưa dùng TU-Berlin.
