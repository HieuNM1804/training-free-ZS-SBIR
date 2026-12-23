# Mẫu số photo chi phối phép thử bỏ từ như thế nào?

23/12/2026 · `research/source-excluded-kernel` nền `4922e206`. Phát triển Ext‑1, phân tích CPU trên dữ liệu đã chấm bằng hai T4, giữ 14.179 sketch và 17.100 photo kể cả ảnh trùng. Dùng nhãn sau chấm. Mỗi lần dùng một từ điển. Các khoảng 95% ghép 5.000 lượt theo 25 lớp seed 42, cố định gallery và hai lần chia từ điển. Các kết quả là thăm dò cơ chế, không phải gain của phương pháp.

## Khi bỏ một nhóm từ ở sketch

Gọi q và p là hai phân bố tên. Khi bỏ nhóm H, điểm còn lại U = ∑_{i∉H} qᵢpᵢ. Nếu chuẩn hóa lại photo trên cùng phần còn lại thì V = U/(1−p(H)). Chuẩn hóa phía sketch chỉ nhân toàn bộ thứ hạng của một truy vấn với cùng hệ số. Một photo dành 90% xác suất cho H chỉ còn 10% trọng số khi so U với V. Phép đo chỉ bỏ phía sketch có thể phạt photo đó dù tương quan trên các từ còn lại rất tốt. Điều này không chứng minh rằng chính CLIP tự tạo ra cùng lỗi trong suy luận gốc.

[Thiết kế 601 tên](role_tailpaired-plan.md) · [Mã](../../../experiments/ext1_pair_replay/role_tailpaired_report.py) · [Bảng](role_tailpaired.txt). Hiệu a là AP khi bỏ nhóm đối chứng trừ AP khi bỏ nhóm có tên đúng. Nhóm đối chứng lấy đều trong những nhóm khác cùng số từ. B1 và W₀ dùng đúng cùng nhóm. Trên 10.214 sketch thuộc 18 lớp có tên, a của W₀ trừ B1 là 26,86 [16,85, 36,58], p hoán vị 0,0002. Chuẩn hóa lại photo W₀ đưa hiệu về 0,44 [−5,40, 5,73]. Trên 851 sketch có tên đúng chắc chắn ngoài top 10 ở cả B1 và W₀, hiệu lần lượt là 13,35 và 1,19 [−2,44, 4,99]. Kiểm định hoán vị áp dụng cho độ nhạy khi xóa, không chứng minh tác dụng của từng tên.

[Thiết kế đối chiếu W₀ và Z](role_tailmass-plan.md) · [Mã](../../../experiments/ext1_pair_replay/role_tailmass_report.py) · [Bảng](role_tailmass.txt) · [Kiểm tra trực tiếp 46.638 hàng](../../../experiments/ext1_pair_replay/role_tailaudit_report.py) · [Kết quả](role_tailaudit.txt). Mẫu chung gồm 774 sketch của 17 lớp có tên đúng nằm ngoài top 10 ở cả W₀ và Z. Cận hạng tính theo [hai phân hoạch](role_tailgroup.md). Đơn vị là điểm AP.

| Hệ | a(U) | a(V) | Mức nhạy với chuẩn hóa photo |
|---|---:|---:|---:|
| W₀ | 18,13 | 5,20 | 12,93 |
| Z | 8,66 | 5,33 | 3,33 |
| W₀ trừ Z | 9,47 [7,82, 10,96] | −0,13 [−4,25, 3,34] | 9,60 [6,88, 12,72] |

Tách chênh 9,60 thành 8,79 do thay đổi ở nhóm đúng và 0,81 do nhóm đối chứng. Chênh lệch khi bỏ nhóm phụ thuộc mạnh vào mẫu số. Trong đối chứng ghép thêm cực đại và kích thước, độ nhạy còn 12,96 ở W₀ trên 320 sketch và 2,29 ở Z trên 1.309 sketch. Hai tập này khác nhau. W₀ yêu cầu ít nhất hai nhóm có cực đại cao hơn, Z dùng ID hai hạng đầu đã lưu. Cả hai đều loại trường hợp nhóm bị bỏ đụng hai tên đầu. Không thể gán phần còn lại cho riêng một từ.

## Khi giữ đủ 601 tên

[Thiết kế](role_tailfull-plan.md) · [Mã](../../../experiments/ext1_pair_replay/role_tailfull_report.py) · [Bảng](role_tailfull.txt) · [Phân tích độ sâu](role_taildepth-plan.md) · [Mã](../../../experiments/ext1_pair_replay/role_taildepth_report.py) · [Bảng](role_taildepth.txt) · [Kiểm tra hòa điểm](../../../experiments/ext1_pair_replay/role_tailties_report.py) · [Bảng](role_tailties.txt).

Giữ sketch B1, photo xác suất W₀. Với u là phân bố đều, đổi cos(q−u,p−u) sang qᵀp tương đương nhân cos với ‖p−u‖ rồi cộng hằng số và nhân hệ số dương chung cho cả truy vấn. Đây là đối chứng cô lập mức tập trung phân bố photo trong xếp hạng. Không xem cấu hình lai này là baseline B1 hoặc W₀ nguyên bản.

| Đo trực tiếp | 851 sketch có tên đúng ngoài top 10 ở B1 và W₀ | 14.179 sketch |
|---|---:|---:|
| AP trung bình trước và sau | 18,69 → 25,96 | 71,05 → 71,81 |
| Hiệu [95%] | 7,26 [4,51, 10,51] | 0,76 [−3,17, 3,99] |
| Không ảnh đúng trong top 200 | 266 → 346 | 716 → 1.314 |
| Mất hết ảnh đúng trong top 200 | 121 | 675 |
| Trong số đó, AP toàn bộ tăng | 104 | 399 |

Trong 851 sketch, 121 mất hết ảnh đúng ở 200 hạng đầu và 41 được khôi phục. Dù vậy, 104 trong 121 sketch bị mất vẫn tăng AP toàn gallery. Hiệu AP trung bình của 121 trường hợp là +2,33 [1,55, 3,27]. Khi cân đều 383 nguồn có cả sketch xếp tên đúng thấp và sketch xếp tên đúng đầu, sau đó cân lớp, hiệu khôi phục độ dài trên nhóm hạng thấp vượt nhóm hạng đầu 7,14 [3,92, 10,63]. Bác bỏ dự đoán rằng độ tập trung của photo gây hại cho AP toàn bộ trong nhóm hạng thấp. Chưa thể đề xuất bỏ hay tăng độ tập trung trên mọi truy vấn.

Các số chuyển trạng thái dùng trực tiếp AP@200 và AP@all riêng từ evaluator. Phép ước lượng phần AP đến từ 200 hạng đầu bằng AP@200 nhân số ảnh đúng ở top 200 chia số ảnh đúng toàn gallery còn phụ thuộc cách xử lý hòa điểm. Một phép thử tổng hợp cho thấy hai lần topk với độ sâu khác nhau có thể lấy thành viên khác nhau khi hòa điểm. Vì chưa lưu thứ tự đầy đủ, không coi phần tách theo hạng là đẳng thức thực nghiệm cho từng truy vấn. Không thay đổi evaluator hoặc gộp ảnh trùng. Phép tách từng từ cần kiểm soát cả mẫu số photo trước khi kết luận riêng cho Z.
