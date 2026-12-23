# CLS nhận cùng lượng attention, vì sao tác động lên truy hồi lại khác?

**Kết quả chính.** CLS nhận 40,20% attention ở sketch và 40,38% ở photo. Khi tách phần CLS được đọc vượt mức chia đều, tác động lên mAP là **−1,211** điểm ở sketch và **−0,101** ở photo. Chênh lệch sketch trừ photo là −1,109 [−2,201, −0,146]. Không thể nhìn vào tỷ lệ attention để chọn bên cần can thiệp.

[Thử nghiệm 17](paths-results.md) cho thấy việc ghi trực tiếp thông điệp của attention 11 vào patch có ảnh hưởng khác nhau giữa hai miền. Chẩn đoán dưới đây giữ nguyên đầu vào MLP, tách nội dung được ghi trực tiếp. Tất cả phép đo dùng Sketchy Ext‑1, 14.179 sketch và 17.100 photo gồm mọi chỉ số trùng. Các cấu hình là đối chứng phân tích sau khi đã biết kết quả từng phần. Không chọn lại làm ứng viên số 18.

## Từ một vector thành ba phần

Mỗi trong 49 patch nhận một hỗn hợp value từ 50 nguồn gồm các patch và CLS. Tách phần đọc đều U, phần G do các vị trí cùng ưu tiên một số nguồn và phần R thay đổi theo vị trí nhận. Đầu ra gốc là tổng của cả ba. Giữ đối tác ở mô hình gốc, thay một miền tại một thời điểm. [Kế hoạch và phương trình](broadcast-protocol.md).

| Đóng góp vào mAP | Sketch | Photo | Sketch trừ photo |
|---|---:|---:|---:|
| U, đọc đều | +2,411 [+0,714, +4,413] | −0,312 [−1,262, +0,623] | +2,722 [+0,654, +5,139] |
| G, ưu tiên nguồn chung | −1,623 [−2,862, −0,509] | −0,342 [−1,313, +0,607] | −1,282 [−2,731, +0,017] |
| R, khác nhau theo vị trí | +0,054 [−0,296, +0,413] | −0,514 [−1,173, +0,043] | +0,568 [−0,188, +1,413] |

[Kết quả đủ tám trạng thái mỗi miền](broadcast.csv) · [Phân bổ theo sáu thứ tự](broadcast-effects.csv) · [Thống kê vector](broadcast-features.csv).

Giả thuyết ban đầu cho rằng việc ưu tiên vài nguồn đặc biệt làm hại photo. Khoảng của G ở photo chứa 0, khoảng chênh lệch cũng chứa 0. **Dừng hướng cân bằng riêng nguồn attention cho photo.** Ở sketch có hai tác động lớn trái chiều. Điều này giải thích vì sao xóa toàn bộ đường trực tiếp làm mất 0,841 mAP ở sketch dù có một thành phần gây hại rõ.

Ba số của mỗi miền cộng thành tác động khi MLP vẫn nhận attention gốc. [Thử nghiệm 17](paths-contributions.csv) còn lấy trung bình trên trường hợp MLP không nhận attention, do đó có mẫu so sánh khác. Trong phép tách này U ở block 11, có cả CLS và bias, khác với phần đọc đều ở [block 12](dc-results.md).

## Phần nguồn chung đến từ đâu?

Phần giống nhau tại mọi vị trí đích chiếm 86,46% năng lượng thông điệp ở sketch và 71,24% ở photo. Mỗi head trung bình có 6,11 và 6,65 nguồn hiệu dụng khi tính cả CLS. Khi xét riêng phân bố trên patch, số tương ứng là 26,14 và 29,90 trên 49 ô. Con số sáu không có nghĩa là CLIP tập trung vào sáu vùng ảnh.

[Tách G](broadcast-cls-protocol.md) thành C do ưu tiên CLS so với chia đều và P do phân phối không đều giữa các patch với cùng khối lượng còn lại. [Tách U](broadcast-bias-protocol.md) thành hằng số B từ các bias của LayerNorm, value, phép chiếu ra và phần Z phụ thuộc trạng thái ảnh. Phân bổ trung bình hai thứ tự thêm từng cặp bên trong mỗi thứ tự của U, G, R. Luôn có $C+P=G$ và $B+Z=U$ theo từng truy vấn cả về phép cộng vector trước đầu đọc và về tổng đóng góp đã phân bổ.

| Nhóm | Thành phần | Sketch | Photo | Sketch trừ photo |
|---|---|---:|---:|---:|
| G | C, ưu tiên CLS | −1,211 [−2,041, −0,494] | −0,101 [−0,910, +0,678] | −1,109 [−2,201, −0,146] |
| G | P, ưu tiên giữa patch | −0,413 [−0,835, +0,062] | −0,240 [−0,506, +0,00012] | −0,172 [−0,638, +0,276] |
| U | B, hằng số | −1,419 [−3,347, +0,425] | +0,457 [+0,145, +0,811] | −1,876 [−4,014, +0,191] |
| U | Z, phụ thuộc trạng thái | +3,830 [+0,896, +6,989] | −0,769 [−1,688, +0,091] | **+4,599 [+1,319, +8,209]** |

[Điểm C và P](broadcast-cls.csv) · [Đóng góp](broadcast-cls-effects.csv) · [Hình học](broadcast-cls-features.csv) · [Điểm B và Z](broadcast-bias.csv) · [Đóng góp](broadcast-bias-effects.csv) · [Hình học](broadcast-bias-features.csv).

C đóng góp 77,75% và 83,68% theo hình chiếu lên G, lần lượt ở sketch và photo. Đây không phải tỷ lệ lỗi AP. Hai thành phần B và Z gần ngược hướng với cosine −0,911 ở sketch và −0,883 ở photo. Tại sketch, chỉ có B cùng G và R cho 62,032 mAP, trong khi khôi phục Z đưa điểm về 69,159. Khi không có B, thêm Z vào G và R chỉ đưa điểm từ 66,195 lên 68,442. Vì vậy không thể dùng chênh lệch 4,599 như mức tăng dự báo của một phương pháp. Z vẫn có thể chứa thông tin vị trí và thiên lệch chung giữa nhiều ảnh.

## Khi thay đồng thời cả hai miền

Giữ B ở cả hai phía. Thay Z độc lập phía sketch và photo. Số trong bốn cột giữa là mAP. Hiệu ở cột phải bằng điểm khi chỉ giữ Z ở sketch trừ điểm khi chỉ giữ Z ở photo.

| Phần còn lại của đường trực tiếp | Không bên nào có Z | Chỉ photo | Chỉ sketch | Cả hai có Z | Hiệu đảo vai [95% đồng thời] |
|---|---:|---:|---:|---:|---:|
| G và R như gốc | 60,660 | 62,032 | 68,932 | 69,159 | +6,900 [+2,604, +11,497] |
| Bỏ G và R | 63,552 | 64,835 | **70,887** | 70,190 | +6,052 [+2,274, +10,011] |

[Kế hoạch](broadcast-joint-protocol.md) · [Thứ hạng](broadcast-joint.csv) · [Hiệu chính và tương tác](broadcast-joint-effects.csv). Một trạng thái gốc và hai đối chứng một phía đã có sẵn. Năm trạng thái còn lại được chấm sau khi đặt kế hoạch.

**Diễn giải hẹp nhất được số liệu ủng hộ.** Giữ Z giúp sketch rõ hơn photo khi B luôn bật. Tác động biên trung bình ở sketch là +7,699 [+4,161, +11,567] trong ngữ cảnh gốc và +6,345 [+2,700, +10,125] khi bỏ G và R. Phía photo là +0,800 [−0,866, +2,374] và +0,293 [−1,158, +1,772]. Cả hai khoảng về tương tác đều chứa 0. Chưa thể khẳng định nên loại Z ở photo. Chênh lệch đảo vai lớn có thể đến từ việc làm hỏng sketch trong cấu hình đảo ngược.

**Mốc cần giữ để đánh giá nghiên cứu.** 70,887 chỉ cao hơn 69,159 đúng 1,728 [−0,267, +3,598] điểm. Một phần chênh lệch đã có khi dùng cùng cách đọc đều ở cả hai miền, đạt 70,190. Không cấu hình nào đạt 71,39. Không thêm ứng viên vào [sổ 17 phương pháp](candidates-17.csv), không dò hệ số hay ghép các đối chứng.

## Phạm vi kết luận và tiền lệ

- [GCNet](https://arxiv.org/abs/1904.11492) khảo sát thông điệp gần như giống nhau giữa các vị trí và [Wang cùng cộng sự](https://arxiv.org/abs/2203.05962) tách các thành phần tần số của ViT. [TraceCLIP](https://arxiv.org/abs/2607.26107) thay cập nhật MLP bằng trung bình vị trí trong một đối chứng. Ở đây còn tách phần chung theo nguồn và đo trực tiếp sự đảo vai của hai miền trên AP.
- [Kobayashi cùng cộng sự](https://aclanthology.org/2020.emnlp-main.574/) cho thấy cần xét cả vector được truyền. [DecompX](https://aclanthology.org/2023.acl-long.149/) phân tích vai trò bias trong phân rã Transformer. Phép đo này giữ hằng số học sẵn làm một thành phần độc lập. Các nhánh cũ research/cls-edge-mask và research/cls-feedback-intervention đã xóa cạnh, đặt value của CLS bằng 0 hoặc thay bằng tham chiếu. Ở đây chỉ đo phần vượt mức đọc đều của CLS khi đầu vào MLP không đổi. Phát hiện này chưa đủ xác lập tính mới của một phương pháp.
- Khoảng đồng thời dùng 50.000 bootstrap ghép theo 25 lớp, seed 42. Hiệu chỉnh Bonferroni trong từng nhóm chín, sáu, sáu và tám so sánh mAP. Không hiệu chỉnh cho toàn bộ lịch sử phát triển trên Ext‑1. Các khoảng thay đổi so với mốc gốc trong bảng thứ hạng là khoảng mô tả riêng từng cấu hình. P@100 và tỷ lệ nguồn trong top 10 là chỉ số phụ.
- Ưu tiên CLS ở hai miền có thể khác về nội dung được truyền, đường truyền sau đó hay sự nhạy cảm của thứ hạng với cùng một thay đổi. Kết quả chưa suy ra CLS mã hóa texture, nền hay hình dạng. Phân biệt phần phụ thuộc nội dung của ảnh với phần phụ thuộc vị trí và các hằng số ở tầng trước vẫn là câu hỏi mở.

[Tái lập và kiểm tra toàn bộ](reproduce-broadcast.md) · [Bản kê SHA-256](broadcast-sha256.txt)
