# Giữ cùng từ mạnh nhất và cùng khoảng điểm

[Giao thức b1b54c29](DIRECT_WORD_MATCHES_PROTOCOL.md) · [Mã 3a047ba5](patchstudy/direct_word_matches.py) · [Ext-1](patchstudy/direct_word_matches_1.json) · [Ext-2](patchstudy/direct_word_matches_2.json)

**Không dùng tỷ phần của từ mạnh nhất làm độ tin cậy trực tiếp.** Trong các cặp photo kề nhau có cùng từ dẫn đầu, cùng sketch và chênh log điểm tối đa 0,01, tỷ phần này cao hơn ở ảnh đúng với tần suất cân bằng 45,41% / 42,86%. Ưu thế của từ dẫn đầu trong [nhóm P376 mạnh](DIRECT_SCORE_LOSS_RESULTS.md) không còn giữ được khi so với đối thủ sát điểm. Tỷ phần của phần còn lại và tỷ phần từ đầu có quan hệ bổ sung, không xem là hai bằng chứng độc lập.

| Bằng chứng ủng hộ ảnh đúng, % | Tám biên đầu Ext-1 | Tám biên đầu Ext-2 | Gần 200 Ext-1 | Gần 200 Ext-2 |
|---|---:|---:|---:|---:|
| Tỷ phần từ mạnh nhất | 45,41 | 42,86 | 45,42 | 45,68 |
| Chuẩn phân bố photo | 49,68 | 54,93 | 48,89 | 55,13 |
| Cosine Q và B | 44,45 | 54,21 | 44,17 | 56,06 |
| Cosine FP | 56,28 | 49,49 | 56,13 | 50,31 |
| Tích vô hướng khi bỏ từ dẫn đầu | 54,57 | 57,05 | 54,57 | 54,31 |
| FP bỏ hướng từ dẫn đầu | 56,84 | 49,40 | 56,76 | 49,93 |
| FP bỏ hướng từ tráo | 56,37 | 49,40 | 56,21 | 50,27 |
| Tương quan logit | 51,99 | 55,80 | 51,92 | 52,58 |

Nhóm tám biên đầu sau khi lọc gồm 10.064 cặp của 5.024 sketch và 9.717 cặp của 4.025 sketch. Trung vị hạng đầu của cặp là 471 / 166. Mỗi cặp gồm hai ảnh khác trạng thái đúng sai. Tính tỷ lệ đúng riêng khi ảnh đúng ở trước hoặc ở sau, lấy trung bình hai chiều. Khoảng 95% theo lớp của tỷ phần từ mạnh nhất là [36,52, 54,40] / [37,62, 49,67]. Với FP là [46,88, 65,82] / [42,16, 57,83]. Bỏ hướng từ thắng thay đổi +0,56 [0,08, 0,94] / −0,09 [−0,78, 0,51] so với FP. Đối chứng chiếu hướng ngẫu nhiên cũng không chỉ ra mức tăng nhất quán. Không dùng phép chiếu bỏ hướng này.

Nới điều kiện cùng từ nhưng giữ độ gần điểm đưa độ phủ lên 13.906 / 12.438 sketch. FP đạt 57,71 [52,75, 62,75] / 53,25 [46,78, 59,62]. Có dấu hiệu thông tin ảnh bổ sung cho đối sánh qua từ nhưng còn bất định ở Ext-2. Đây là độ chính xác trên cặp sau khi chọn đối thủ bằng P376. Không suy ra mức tăng mAP toàn tập.

Nhánh research/direct-word-matches, [cache và thiết bị](DIRECT_GAP_RESULTS.md), chạy direct_word_matches.py qua training-free.ipynb, A100-SXM4-40GB. Chấm bằng P376 với lô 512, đo lại tích của 32.875 tọa độ theo lô 768 cặp sketch–photo. Mọi phân nhóm chỉ sau xếp hạng. Hạng biên gần 200 chọn theo khoảng cách tới hạng 200, hòa ưu tiên vị trí trước. Bootstrap ghép theo lớp 10.000 lần seed 42, giữ trọng số cặp và cân bằng hai chiều, chưa hiệu chỉnh nhiều phép thử. Không dùng TU-Berlin.
