# Hai địa chỉ từ cho mỗi photo

[Thiết kế](TWO_WORD_PROTOCOL.md) · [Xây chỉ mục và phép cộng](patchstudy/two_word.py) · [Kiểm tra thứ tự từ điển](patchstudy/two_word_ties.py) · [Kết quả 1](patchstudy/two_word_1.json) · [Kết quả 2](patchstudy/two_word_2.json) · [Sửa phá hòa 1](patchstudy/two_word_ties_1.json) · [Sửa phá hòa 2](patchstudy/two_word_ties_2.json)

**Dừng cách cộng điểm của hai mã.** Vượt FP 7,00 [3,83, 10,24] / 8,96 [3,98, 14,01] điểm nhưng kém hai từ cao nhất của nhóm ở Ext-1. Dùng mã phụ chỉ để phá hòa tốt hơn phép cộng nhưng không tách được lợi thế khỏi đối chứng cùng dung lượng một từ và một trọng số.

| Bộ nhớ phần theo ảnh | Quy tắc | Ext-1 | Ext-2 |
|---|---|---:|---:|
| 512 số thực | FP | 69,16 | 64,69 |
| 32.875 số thực | P376 | 76,44 | 75,32 |
| 32.875 số thực | QG | 84,05 | 77,65 |
| 2 byte | Từ đứng đầu nhóm | 75,13 | 71,66 |
| 4 byte | Từ đứng đầu và xác suất float16 của QG | 77,47 | 76,44 |
| 4 byte | Cộng hai từ của ảnh | 69,94 | 72,48 |
| 4 byte | Cộng hai từ của nhóm | 77,31 | 72,50 |
| 4 byte | Cộng từ chung và từ riêng đề xuất | 76,15 | 73,65 |
| 4 byte | Cộng sau tráo trong nhóm | 71,17 | 67,92 |
| 4 byte | Phá hòa bằng từ đứng thứ hai của nhóm | 77,20 | 73,23 |
| 4 byte | Phá hòa bằng từ riêng của từng ảnh | 77,49 | 75,93 |
| 4 byte | Phá hòa theo min, bỏ trừ nền | 77,60 | 75,74 |
| 4 byte | Phá hòa bằng từ riêng đề xuất | 77,72 | 76,66 |
| 4 byte | Phá hòa sau tráo trong nhóm | 75,13 | 72,45 |

Các dòng phá hòa ưu tiên điểm sketch tại từ chung cao nhất, sau đó ưu tiên điểm của từ phụ. Có 94 / 56 giá trị từ chung, nhóm lớn nhất chứa 882 / 961 ảnh. Dùng phép cộng thì có 2.670 / 1.917 cặp không thứ tự phân biệt. Điểm cao nhất của phép chọn mã phụ không dương ở 12 / 4 ảnh. So với tráo trong nhóm, phá hòa bằng từ riêng đề xuất tăng +2,59 [1,49, 3,94] / +4,22 [1,84, 7,46]. So với giữ một từ và trọng số, chênh chỉ +0,25 [−1,79, 2,13] / +0,22 [−3,44, 4,05]. Bỏ trừ nền làm mất 0,12 / 0,92, hai khoảng chứa 0. Không đủ bằng chứng cho thành phần mới.

Số byte tính riêng payload tại từng photo, vòng mã hóa có kiểm tra ép kiểu uint16 rồi giải mã. Tính điểm bằng địa chỉ đã chuyển sang int64 trên GPU. Còn chi phí từ điển dùng chung, thời gian dựng chỉ mục phụ thuộc gallery và bộ nhớ làm việc. Mốc 32.875 số ghi cho bảng điểm tiền tính. Có thể lưu vector ảnh nhỏ hơn rồi tính lại khi truy hồi.

## Tái lập và đính chính

Nhánh research/sketch-two-word, Colab NVIDIA A100-SXM4-40GB qua training-free.ipynb. Giao thức 9188e76e, mã đầu 3f59de57. Dùng [dữ liệu như P376](WORD_GEOMETRY_RESULTS.md) sau đó chạy hai script two_word và two_word_ties, mỗi script trong cùng thư mục đầu ra với log trùng tên. Chi tiết trong [hướng dẫn ban đầu](CONDITIONAL_RESULTS.md). Chấm theo lô 384 truy vấn độc lập, khoảng bootstrap 95% ghép theo lớp với 10.000 lượt, seed 42.

Bản đầu của riêng cột ordered đã gán hạng duy nhất trước khi tráo gallery nên không kiểm tra được các ảnh trùng cả hai mã. Bỏ hai cột ordered và ordered_43 ở hai tệp two_word. Mọi dòng phá hòa ở bảng dùng f884c9bd, tráo trước khi sắp ổn định cả hai khóa, đối chiếu NumPy lexsort cho ba truy vấn đầu mỗi split, từng biến thể và hai seed. Khi đổi seed phá hòa 42 sang 43, điểm 77,721 / 76,663 thành 77,712 / 76,699. Việc kiểm tra bổ sung các mã phụ khác trên cách xếp hai khóa là hậu kiểm. Chưa chấm TU-Berlin.
