# Điều gì đã được sửa trên Ext‑1?

[Tương tác khi xếp hạng](route_factor.md) · [Thang đo](route_offset.md) · [Cặp sai kéo dài](route_xor.md) · [Đổi truy vấn tự nhiên](role_exchange.md) · [Đối chứng theo nguồn](role_peer.md) · [Hướng của patch](redraw_span.md) · [Hướng phân biệt lớp](redraw_contrast.md) · [Đích từng photo](role_specific.md)

[Tách đường qua MLP](route_mediation.md) · [Đảo chiều và toàn bộ từ](route_symmetric.md) · [Đo lại bằng AP](route_mediated_ap.md)

[Chênh giữa hai miền](route_asymmetry.md) · [Hai tên đầu](route_reversal.md) · [Can thiệp attention](ordered_spatial.md) · [Tác động đến CLS](route_delivery.md)

[Trần xác suất tên](choice_bound.md) · [Cùng tên qua nhiều bản vẽ](redraw_name.md) · [Đọc 49 patch và chuyển tên](route_transfer.md)

[Kết luận và tiêu chí chọn hướng](assignment_findings.md) · [Giới hạn khi chỉ sửa ảnh nguồn](source_budget.md) · [12 block](direction_layers.md) · [Hai tên khác nghĩa](event_names.md) · [Tổn thất AP](event_cross.md)

[Khôi phục CLS](code_inverse.md) · [Một tên chi phối](code_dominance.md) · [Đối chứng cùng điểm](event_pair.md) · [Tập hai tên](distinct_pair.md)

18/12/2026 · Thử nghiệm phát triển, không có điểm kiểm tra độc lập. [Mốc nền và từng lớp](ext1_status.md) · [Số liệu đầu đọc 78,014](refine_measure.txt)

## Từ hạng đến cơ chế

1. **Cùng hướng, khác thứ tự.** Giữ mọi góc và ID đầu, thay độ dài theo hệ số đã suy từ posterior giúp +3,420 mAP so với chuẩn L1. [1,311 điểm](refine_side.md) đến từ việc chỉ thay phần lệch khỏi trung bình trong lớp của photo đang là đáp án sai.
2. **Thiên lệch lặp qua lớp.** Chỉ dùng 23 lớp khác để phân nhóm ảnh [thường gây nhầm](refine_recurrence.md). Phía này đóng góp +1,697 và phía còn lại −0,386. Nếu xác định nhóm bằng biểu diễn thuần ảnh thì hiệu giữa hai phía giảm từ 2,083 còn 0,400. Điều này đặt giới hạn cho cách giải thích hoàn toàn do phông nền.
3. **Rủi ro ở cả hai vai trò.** Giữ gần bằng nhau mức ưu tiên 601 tên và cùng ID đứng đầu trên cả hai bảng. [Ảnh phân tán xác suất](refine_ambiguity.md) gây nhiều tổn thất hơn cả khi là đáp án đúng và sai. Sau khi ghép thêm xác suất đầu thì CI của chênh tổn thất chứa 0.
4. **Kiểm tra can thiệp.** [Chuyển xác suất đầu giữa hai photo](refine_swap.md) đảo chiều ưu tiên trong 2 vai trò. Khi sketch khác lớp nhưng trùng từ đầu thì tăng xác suất từ đó làm nhầm mạnh hơn. Các thứ hạng trung gian có nhãn chỉ được dùng cho chẩn đoán.

## Các giả thuyết bị loại

- [Đối thủ gần mặt phân cách](decision_distance.md) dự báo đổi tên ở miền đối diện kém hơn từ hạng hai theo logit. Trên bảng hợp, sau khi lấy mức khác lớp làm tham chiếu, chênh là −9,61 và −11,22 điểm phần trăm cho hai chiều.
- [Quan hệ ngữ nghĩa giữa các từ](opposite_text.md) chưa dự báo tốt qua cả hai chiều. Tín hiệu ở nhóm từ mở rộng có vẻ tốt hơn ở chiều sketch sang photo nhưng phụ thuộc vào tập tên và nhóm ảnh đối chứng.
- [Kiểm tra trên tokenizer CLIP](native_prediction.md) cho thấy tín hiệu dương 0,0480 khi so ảnh nguồn với tất cả ảnh cùng lớp khác nguồn, trong đó −0,0121 là phần phân biệt với các nguồn khác và +0,0601 đến từ khác biệt trung bình giữa nhóm ảnh nguồn và ảnh bổ sung. Vì vậy phải kiểm tra riêng tuyên bố về phân biệt từng instance.

## Thông tin ngữ nghĩa của mỗi ảnh

Với p là posterior trên bảng từ và μ là prior, B là tổng p²/μ. [Số liệu](information_state.txt) cho trung vị B ở sketch 122,15 và ở photo 412,28. Trên các cặp ghép, B xếp đúng phía xác suất đầu cao hơn 83,02% [76,78, 88,65]. [Chuẩn hóa L2](information_state-plan.md) đơn thuần cho 74,252 mAP, giảm 3,762 [2,408, 5,262]. Tỷ lệ thắng ảnh nguồn tăng 0,887 điểm phần trăm [−0,021, 1,748], CI còn chứa 0.

[MVP đặt B bằng nhau theo từng ảnh](equal_info.md) đạt 75,544 mAP, giảm 2,470 [1,250, 3,670] so với 78,014. Tỷ lệ ảnh nguồn thắng một nguồn khác cùng lớp tăng 1,254 điểm phần trăm [0,469, 2,151]. Khi cân đều nguồn cho cả hai chỉ số, 16/25 lớp giảm AP nhưng tăng tỷ lệ thắng. Thử nghiệm trượt ngưỡng. Không điều chỉnh tham số để cứu hướng này.

Không dùng lớp, ảnh ghép, số lượng từng lớp hay thông tin phân nhóm photo khi mã hóa một truy vấn. Bảng từ, prior, cách giải nghiệm và mọi quyết định từ phân tích đều thuộc giai đoạn phát triển trên Ext‑1. Ảnh trùng không bị loại.
