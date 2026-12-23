# Lệch hướng lặp lại qua những nguồn khác nhau

**Kết luận trên Ext‑1.** Sau khi chia 2.500 ảnh nguồn thành hai nửa không chung ID, độ lệch hướng sketch–photo lặp lại ở 25/25 lớp. Khi dùng riêng 14.600 photo ngoài danh sách ảnh nguồn làm tham chiếu, hướng chiếm **66,82% [56,31, 82,73]** phần giảm biên cosine trung bình lớp đã định tâm. Kết quả này gần ước lượng [66,31% từ phép đo đầu](gap.md). Tất cả vẫn là phép phân tích trên cùng tập phát triển.

## Kiểm tra sự phụ thuộc vào ảnh nguồn

Mỗi lớp có 100 nguồn. Chia nguồn thành hai nhóm A và B, mỗi nhóm 50 ID, seed 42. Mọi sketch cùng nguồn ở cùng nhóm. Mỗi nguồn có trọng số bằng nhau. Định tâm và lấy hướng đơn vị của trung bình từng lớp riêng theo nhóm và miền. Nhóm E gồm những photo có ID ngoài cả hai danh sách. Số vector photo fixed-prefix giống hệt theo từng byte giữa A và B, giữa A và E, giữa B và E đều bằng 0. Phép kiểm tra này chưa loại trừ các ảnh gần giống. Vẫn sử dụng mọi bản trùng trong gallery chính thức. Chia nhóm chỉ để tính tích vô hướng sau khi đã chấm điểm.

| Mức giống giữa hướng của cùng lớp, khác nhóm nguồn | Fixed-prefix | CLS cuối |
|---|---:|---:|
| Sketch với sketch | 0,9932 | 0,9920 |
| Photo với photo | 0,9838 | 0,9780 |
| Sketch với photo, trung bình hai chiều | 0,7769 | 0,6363 |
| Chênh lệch trong miền trừ liên miền | 0,2116 [0,1769, 0,2509] | 0,3487 [0,3028, 0,4022] |

Với hướng đơn vị sketch và photo ký hiệu $u_q,u_p$, hàng cuối bằng trung bình của $(u_{qA}-u_{pA})^\top(u_{qB}-u_{pB})/2$ theo lớp. Độ tương đồng rất cao giữa các trung bình cùng miền không đồng nghĩa mỗi sketch đều được nhận dạng đúng.

| Tham chiếu chéo, fixed-prefix | Δ do độ dài | Δ do hướng [95%] | Hướng trừ độ dài [95%] |
|---|---:|---:|---:|
| Photo nửa còn lại | −0,04337 | −0,09044 [−0,09918, −0,07461] | −0,04707 [−0,06648, −0,02244] |
| Sketch nửa còn lại | −0,03073 | +0,08325 [+0,07087, +0,08918] | +0,11398 [+0,08549, +0,13322] |
| 14.600 photo nhóm E | −0,04022 | −0,08098 [−0,09214, −0,06338] | −0,04076 [−0,05998, −0,01782] |

Δ dùng biên khi truy vấn bằng sketch trừ biên khi dùng photo. Đổi miền của nhóm tham chiếu đảo dấu phần hướng. Hướng chiếm 67,59% [57,14, 82,67] phần suy giảm khi tham chiếu là photo bên kia. Hai khoảng của hiệu giữa tác động hướng và độ dài đều âm khi tham chiếu là photo. Với CLS cuối, khoảng tương ứng chứa 0. Hạn chế này quan trọng khi xác định phạm vi phát hiện.

## Một phép xoay cứng có thể khớp mọi lớp không?

Nếu cùng một ma trận trực giao biến mọi hướng lớp sketch thành hướng lớp photo thì cosine giữa hai lớp sketch bất kỳ phải bằng cosine giữa hai lớp photo tương ứng. Gọi $D_A,D_B$ là hai ma trận chênh lệch cosine trong miền (sketch trừ photo) ở A và B. Trên 600 ô ngoài đường chéo, sai khác RMS quan sát là 0,1202. Trung bình tích $D_{A,ij}D_{B,ij}$ bằng 0,01408. Bỏ hẳn từng lớp rồi tính lại tâm cho các lớp còn lại cho khoảng 0,01209–0,01504.

Điều kiện để khớp chính xác các hướng quan sát bằng một phép xoay duy nhất không thỏa. Kết quả vẫn cho phép một phép xoay xấp xỉ làm giảm một phần lỗi. Không học phép xoay bằng nhãn, cặp nguồn hay thống kê gallery.

## Lệch hướng có liên quan tới lớp sai cụ thể không?

Với mỗi lớp truy vấn trong A, đo cosine của hướng sketch và hướng photo với từng hướng photo sai lớp trong E. So thứ tự 24 lớp sai đó với số điểm AP mất do từng lớp sai trong B. Đổi vai A và B rồi lấy trung bình. Chi phí theo lớp sai lấy từ các cặp đảo trên **toàn bộ gallery**. E chỉ dùng trong thống kê hướng. Gọi $p$ là cosine photo–photo, $q$ là cosine sketch–photo.

| Đại lượng đối chiếu với mất AP | A giải thích B | B giải thích A | Trung bình theo 25 lớp [95%] |
|---|---:|---:|---:|
| Độ giống photo–photo $p$ | 0,434 | 0,417 | 0,426 [0,345, 0,504] |
| Độ giống sketch–sketch | 0,481 | 0,484 | 0,482 [0,412, 0,552] |
| Độ giống sketch–photo $q$ | 0,526 | 0,531 | 0,528 [0,464, 0,589] |
| Mức thay đổi $q-p$ | 0,262 | 0,294 | 0,278 [0,195, 0,359] |
| Tương quan hạng riêng phần của $q-p$ khi kiểm soát hạng $p$ | 0,343 | 0,379 | **0,361 [0,287, 0,433]** |

Tương quan riêng phần dương ở 24/25 lớp. Hai cách tính qua phép chiếu và công thức vô hướng khớp trong $10^{-12}$. Đổi sang trung bình đều các truy vấn trong lớp cho 0,360 [0,285, 0,434]. Bỏ từng hàng lớp truy vấn khỏi trung bình cho khoảng 0,348–0,378. Bỏ ba hàng cao nhất còn 0,322. Đây là kiểm tra độ nhạy bổ sung, giữ nguyên tập photo và mọi thứ hạng. Chưa xác định nguyên nhân từ texture, màu hay nền.

**Theo tầng.** Cùng đích là mất AP cuối, tương quan riêng phần với sai lệch biểu diễn sau MLP 4, 7, 9, 10 và 11 lần lượt bằng 0,053, 0,230, 0,273, 0,324 và 0,361. Trong khi đó cosine hướng giữa hai miền tăng từ 0,228 ở MLP 4 lên 0,777 ở MLP 11. Sai lệch tổng thể giảm dần ở các điểm trên, nhưng phần còn lại liên quan ngày càng rõ với nhầm lớp. So với MLP 10, chênh lệch tương quan ở MLP 11 có khoảng chứa 0. Không dùng các điểm dừng trung gian như một phép chọn tầng.

Cả hai phân tích dùng 5.000 lượt bootstrap theo 25 lớp, seed 42. Với trung bình lớp, tính lại tâm của hai nửa nguồn ở từng lượt. Với tương quan, lấy mẫu lại các hàng lớp truy vấn, điều kiện trên các nhóm ảnh đã chia và gallery cố định. Hai nửa nguồn chia sẻ các lớp và tập ảnh tham chiếu, không phải hai tập kiểm định độc lập. Các kiểm tra phụ và phân tích theo tầng có tính thăm dò. Không suy ra tăng mAP từ tương quan.

[Xem biểu đồ](geometry.html) · [Kế hoạch tách nguồn](disjoint-protocol.md) · [Kế hoạch đối chiếu lỗi](relations-protocol.md) · [Đo trên GPU](../../../experiments/ext1_visual_error_audit/disjoint.py) · [Tách hướng trên CPU](../../../experiments/ext1_visual_error_audit/disjoint_report.py) · [Tương quan và độ nhạy](../../../experiments/ext1_visual_error_audit/relations_report.py)

[Bảng theo hướng](disjoint.csv) · [Các tầng](disjoint-stages.csv) · [Ma trận trong miền](relations-geometry.csv) · [Tương quan](relations.csv) · [Từng lớp](relations-by-class.csv) · [Độ nhạy](relations-sensitivity.csv) · [Tương quan theo tầng](relations-stages.csv)
