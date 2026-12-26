# P203 · Dịch LayerNorm và độ phân tán điểm từ làm thay đổi xếp hạng

Hai dự đoán chẩn đoán qua tiêu chí đã khóa trên Ext‑1 phát triển. Chưa chọn phương pháp chuyển giao. Kaggle offline, 14.179 sketch, 17.100 photo, 25 lớp, giữ bản trùng. Một ảnh RGB mỗi đầu vào và một cosine. Bootstrap ghép lớp 10.000 lượt, seed 42. Xem plan.md, sources.md và decision.json.

R dùng căn xác suất, U dùng xác suất chuẩn L2. Với photo cố định RFP, G là mAP(U) trừ mAP(R). Trên sketch FP không residual và MLP, bật cả hai bias làm R mất 8,908 và U mất 1,346 mAP. Trong 7,562 điểm chênh lệch, phân rã Shapley hai thành phần gán 5,998 [4,779, 7,345] cho dịch LayerNorm cuối và 1,564 [1,127, 2,021] cho bias attention. Riêng dịch cuối làm R giảm 6,004 và U giảm 0,006 theo trung bình hai thứ tự bật. Các hiệu ứng phụ thuộc đầu đọc.

Giữ nguyên thứ tự từ, thay dãy logit bằng dãy đã sắp của bản có bias làm R giảm 7,577 và U tăng 1,392. Giữ nguyên dãy giá trị và chỉ đổi thứ tự làm R giảm 3,077 và U giảm 3,593. Chênh hai tác động lên G là 9,485 [6,484, 13,024], dương ở 23 lớp. Cùng đối chiếu trên top 200 là +17,457 ảnh đúng và trên khối lượng lỗi chung sâu được sửa là +0,256 [0,025, 0,536] điểm theo mẫu. Đây là hai phép phân rã riêng, chưa chứng minh đường truyền từ dịch cuối đến độ phân tán. Phép thay dãy cũng đổi hình dạng phân bố.

| Đầu đọc | mAP@all | mAP@200 |
|---|---:|---:|
| CLIP | 30,161 | 42,341 |
| FP | 69,159 | 77,421 |
| Qproj | 70,186 | 78,325 |
| P01 | 70,326 | 78,678 |
| Psham | 70,353 | 78,495 |
| RFP | 75,318 | 77,222 |
| UFP | 73,031 | 75,095 |
| RA | 73,467 | 75,552 |
| UA | 71,847 | 73,703 |
| RL | 70,367 | 73,408 |
| UL | 73,180 | 75,338 |
| RAL | 66,409 | 69,284 |
| UAL | 71,685 | 74,006 |
| RPerm | 72,241 | 74,440 |
| UPerm | 69,437 | 71,959 |
| RSpread | 67,741 | 71,039 |
| USpread | 74,423 | 76,497 |
| Best201 | 75,783 | 78,800 |
| Best202 | 76,763 | 79,489 |
| VisualCross | 67,661 | 76,276 |

## Đối chứng và tác động lên thứ hạng

Giữ sketch FP, thay photo FP bằng Route làm mAP ảnh thuần giảm 1,498 [−2,919, −0,219] và mAP dùng căn xác suất tăng 1,445 [0,254, 2,600]. Tương tác thăm dò là +2,943 [1,258, 4,848]. Đối chứng VisualCross giữ hai đầu đọc ảnh của Best202 và bỏ chữ. FP và Route dùng cùng truy vấn prefix cố định trên 49 patch. Route giữ bias, residual CLS và MLP cuối. Cùng 32.875 token ở hai miền.

| Best202 so với | Δ mAP | CI95 | Lớp tăng | Sửa | Hỏng | Vào 200 | Ra 200 |
|---|---:|---:|---:|---:|---:|---:|---:|
| CLIP | +46,602 | [40,801, 52,541] | 25 | 28682825438 | 3489507937 | 1678132 | 619056 |
| FP | +7,604 | [5,084, 10,139] | 23 | 4904542010 | 3166541156 | 1014982 | 920455 |
| Psham | +6,410 | [4,031, 8,849] | 23 | 4491410653 | 3268415964 | 1022330 | 958815 |
| VisualCross | +9,102 | [6,368, 12,009] | 23 | 5403161789 | 3256535114 | 1038356 | 901256 |
| RFP | +1,445 | [0,254, 2,600] | 15 | 2443749060 | 3062511209 | 989180 | 930475 |
| Best201 | +0,980 | [-0,097, 2,019] | 16 | 3031335997 | 3852112110 | 1092284 | 1077916 |

Best202 trượt ngưỡng +2 so với Best201. Theo thứ tự KD có tính hòa, 11.212 sketch có sửa ròng, đóng góp +2,677 điểm trên toàn tập. 2.967 sketch còn lại làm mất 1,696 điểm và hỏng ròng 2.107.655.513 cặp. Tổng số ảnh đúng vào top 200 tăng ròng 14.368 nhưng hạng trung bình ảnh đúng xấu đi 95,12 vị trí [8,55, 189,54]. Xác suất xếp đúng một cặp khi lấy đều sketch giảm 0,577 điểm phần trăm. Cặp có chung ảnh phụ thuộc nhau. AP phụ thuộc độ chính xác tại từng hạng dương. Xem triage.json, effects.json và paired.json.

142 phần khớp hai tệp đầy đủ. Sai lệch tối đa của bốn chỉ số trên 11 đối chứng chung P202 bằng 0. Khi đảo gallery trong kiểm tra, 26 phép so có vị trí top 200 khác do đồng điểm. AP và AP@200 giữ nguyên. Hai T4 mất 4.450 và 4.316 giây cho 20 cấu hình, bộ nhớ đỉnh khi lập chỉ mục 7.806.941.696 byte mỗi GPU. Bước tiếp theo kiểm tra đường tác động riêng của dịch LayerNorm cuối khi giữ thứ tự từ và tách hiệu ứng co logits đồng đều khỏi thay đổi hình dạng phân bố.
