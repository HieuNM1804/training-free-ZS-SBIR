# Chuyển hai hướng đầu đọc về cùng từ chưa vượt cộng FP

[Giao thức a779bdac](READOUT_TRANSPORT_PROTOCOL.md) · [Mã 302d7819](patchstudy/readout_transport.py) · [Ext-1](patchstudy/readout_transport_1.json) · [Ext-2](patchstudy/readout_transport_2.json)

**Loại phương pháp.** Chuyển về từ chung đạt mức tăng mAP +7,61 [5,43, 9,87] / +10,22 [6,58, 14,11] so FP. So với P376, chênh chỉ +0,33 [−0,04, 0,71] / −0,41 [−0,96, 0,11]. So với cộng thẳng FP, còn −0,02 [−0,21, 0,15] / +0,09 [−0,19, 0,37]. Dữ liệu chưa ủng hộ một đóng góp mới từ việc chọn từ chung. CI 95% ghép lớp 10.000 lần, seed 42.

Từng ô ghi mAP, P@100 hoặc P@200, tỷ lệ trắng top 200, hạng đúng đầu tiên trung bình từ 1 và R@1 theo ID trong [100 nguồn cùng lớp](SOURCE_TEST_RESULTS.md). Các hàng cộng đều dùng hệ số 2,8249133 và log điểm P376.

| Phương án | Ext-1 @all | Ext-2 @200 |
|---|---|---|
| FP | 69,16 / 76,85 / 3,51 / 38,05 / 3,43 | 64,69 / 61,53 / 2,60 / 21,01 / 3,58 |
| P376 | 76,44 / 82,22 / 7,03 / 74,09 / 1,78 | 75,32 / 73,29 / 5,29 / 38,08 / 1,87 |
| Cộng FP | 76,79 / 82,33 / 6,62 / 68,59 / 2,33 | 74,83 / 72,93 / 4,90 / 34,43 / 2,15 |
| Cộng cosine hiệu hai vector | 76,14 / 82,12 / 6,97 / 71,93 / 2,00 | 74,99 / 72,99 / 5,20 / 36,66 / 1,97 |
| Cộng tích hai hướng tại chỗ | 76,67 / 82,21 / 6,81 / 70,40 / 2,16 | 74,83 / 72,92 / 4,96 / 35,42 / 2,02 |
| Cộng chuyển thẳng | 76,76 / 82,23 / 6,74 / 69,86 / 2,21 | 74,80 / 72,91 / 4,93 / 35,11 / 2,03 |
| Cộng qua từ tráo | 76,75 / 82,25 / 6,79 / 69,44 / 2,28 | 74,78 / 72,89 / 4,92 / 35,21 / 2,08 |
| Cộng qua từ khớp | 76,77 / 82,31 / 6,85 / 70,94 / 2,15 | 74,92 / 73,01 / 4,98 / 35,72 / 2,04 |
| Riêng D | 69,73 / 76,90 / 4,00 / 43,17 / 2,91 | 64,91 / 62,14 / 2,92 / 23,35 / 3,08 |

Tráo từ làm giảm 0,019 [−0,048, +0,085] / 0,132 [0,028, 0,235] mAP. Chênh D tuyệt đối trung bình giữa từ đúng phép ghép và từ tráo chỉ khoảng 0,013. Phép cộng không duy trì lợi thế trong nhóm FP vượt mốc siêu bội và P376 trắng. Ở đây D đứng riêng vượt mốc cho 187/217 và 124/161 truy vấn. Cộng D vào log điểm chỉ còn 3/217 và 2/161. Cộng FP cũng chỉ đạt 3/217 và 7/161. Phân nhóm dựa trên chính kết quả FP và P376. Chưa có bằng chứng rằng thay đổi hệ số sẽ giúp trên toàn tập.

## Kiểm tra

Chạy trên A100 qua training-free.ipynb. Ở lần đầu 9a25b1da, kiểm tra bảo toàn chuẩn dừng trước chấm vì từ gốc float32 lệch chuẩn đơn vị tối đa 1,55e−7. Chuẩn hóa lại riêng từ làm mốc hình học bằng float64, giữ nguyên logit và hệ số. Lần chạy 302d7819 đạt sai số chuẩn dưới 4e−16. Dựng từng vector theo 32.875 từ cho 6 × 5 cặp so với công thức rút gọn, sai số dưới 5e−15. Đổi, thêm, lặp photo và sketch ở mức đặc trưng gây sai số dưới 3e−14. Kết quả chưa được dùng để xác nhận phương pháp từ ảnh gốc. Hai split đã dùng phát triển.
