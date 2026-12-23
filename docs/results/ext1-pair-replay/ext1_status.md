# Những lỗi đã sửa được trên Sketchy Ext‑1

18/12/2026 · Tập phát triển duy nhất · 14.179 sketch, 17.100 photo, 25 lớp · OpenAI CLIP ViT-B/32 đóng băng · Kaggle T4 · [Bảng từng lớp](ext1_status.txt) · [Mã kiểm tra](../../../experiments/ext1_pair_replay/ext1_status_report.py)

**78,01 mAP và 80,18 P@100** với một vector ngữ nghĩa cho từng ảnh. Phương pháp có dùng từ công khai, không cần ảnh tham chiếu hay phân bố gallery. Điểm pure visual giữ ở **72,53**. Chưa có ước lượng trên tập độc lập. Mọi hiệu bên dưới là điểm phần trăm trên Ext‑1, không so kết quả một split với trung bình nhiều split.

| Phương án | mAP@all | P@100 | Cách đọc kết quả |
|---|---:|---:|---|
| Fixed-prefix không ảnh seen |69,16|76,85|Mốc thuần ảnh cùng quy tắc|
| [R, moment theo độ dài đóng góp của patch](radial.md) |72,53|78,08|+3,37 so với mốc trên, CI95 [2,33, 4,37]|
| B1 gốc k=601 β=30 |68,80|73,71|Chạy lại từ CLIP, khớp mốc lưu|
| W0 |74,59|76,09|601 tên, một prompt mỗi miền|
| B1 × W0 |74,67|76,97|Đối chứng mạnh đã lưu|
| [Tất cả từ đơn của tokenizer](native_support.md) |75,10|80,40|Đổi tập từ đơn thuần thiếu ổn định|
| [Hợp hai tập tên đồng đều](support_split.md) |75,19|80,45|Đối chứng cùng tài nguyên|
| [D, thay prior qua đáp ứng theo ngữ cảnh](role_prior.md) |76,52|81,28|Loại, CI của chênh với tích chứa 0|
| [Dùng mạo từ để sàng tên](slot_support.md) |76,87|79,73|Loại, 7/25 lớp tăng so với tích|
| Lưu posterior p cùng prior như ứng viên |74,04|76,10|Thiếu hiệu chỉnh tiên nghiệm lặp|
| [Đếm prior một lần trong phép đối sánh](refine_measure.md) |**78,01**|80,18|Vượt sàng lọc ban đầu trên tập phát triển|
| [Chiếu thứ tự attention](ordered_spatial.md) |78,15|80,19|Loại, chênh với z +0,131 [−0,149, 0,410]|
| [Đổi phân bố patch, cập nhật MLP](route_mediated_ap.md) |78,29|79,79|Đối chứng FF, chênh với z +0,275 [−0,894, 1,275]|
| [Đổi phân bố patch, giữ đáp ứng MLP gốc](route_mediated_ap.md) |78,78|80,04|Đối chứng FN, chênh với z +0,770 [−0,390, 1,885]|

**Quyết định sau khi tách attention và MLP.** 78,78 là điểm danh nghĩa cao nhất trong bảng. Giữ z ở 78,01 làm mốc có tên. Cả ba hàng cuối đều phát triển từ z, chưa vượt z ổn định. Đầu vào RGB chuẩn, không làm xám, không tạo ảnh biên, không tạo thêm góc nhìn. [Kiểm tra chéo các tầng](route_factor.md) và [đo thiên lệch theo photo](route_offset.md) chỉ là đối chứng.

## Thứ hạng thay đổi khi góc giữa hai ảnh giữ nguyên

Chuẩn hóa từng vector mới cho tổng tọa độ bằng một làm mAP giảm từ 78,014 xuống 74,594. Chênh **+3,420 [1,699, 5,299]** đến từ độ dài của vector photo, vì hướng và từ đứng đầu không đổi trên mọi ảnh. [Phân rã](refine_audit.md) cho thấy thành phần thay đổi theo từng photo trong lớp đóng góp +1,682 [1,351, 2,039] điểm, dương ở 25/25 lớp. Thành phần thay đổi giữa trung bình lớp đóng góp +1,738 [−0,126, 3,710]. Phép tách chỉ để phân tích, có dùng nhãn sau khi tính điểm.

[Tách tiếp 1,682 điểm](refine_side.md) cho thấy +1,311 [1,033, 1,598] đến từ thay đổi phía photo sai và +0,372 [0,177, 0,566] từ photo đúng. Phần phía sai dương ở cả 25 lớp. Tỷ lệ 77,9% áp dụng cho thành phần biến thiên trong lớp khi so với chuẩn L1, không áp dụng cho toàn bộ mức tăng so với mốc cũ.

Khi so trực tiếp với W0, khả năng chọn ảnh nguồn trong lớp tăng từ 54,71% lên 54,92%, chênh +0,21 [−0,47, 1,09] điểm phần trăm. Chưa có bằng chứng cải thiện đáng tin ở cấp instance. [Một từ đứng đầu](refine_pivotal.md) chiếm trung bình 72,42% điểm với ảnh nguồn. Nếu dùng ảnh nguồn để nhận diện rồi trừ phần đóng góp đó trong phân tích, mAP mất 24,02 điểm. Trừ từ thứ hai chỉ mất 1,37. Đây là giới hạn quan trọng khi dùng biểu diễn ngữ nghĩa cho truy hồi chi tiết.

## Vì sao xác định được lỗi mà vẫn khó sửa?

- **Một biểu hiện dễ đo có thể không phải nguyên nhân.** Với cùng ảnh gốc, sketch thưa thường khó hơn. [Hạ attention vào các patch lặp](content_measure.md) đã đưa tỷ lệ này ở block 11 từ 33,84% xuống 7,46% nhưng làm mAP giảm **3,17** ở toàn tập và giảm ở cả 25 lớp. Nhiều patch trắng có thể là triệu chứng của việc thiếu nét. Can thiệp đồng thời 11 block chưa cho biết vai trò từng block.
- **Có thể xác định vị trí tín hiệu mà vẫn thiếu cách đọc đúng.** Trên 35.852 cặp vẽ cùng nguồn, [đổi chéo attention và value](interchange.md) quy 72,3% thay đổi của chỉ số đồng biến lớp gây nhầm cho phần value riêng từng patch, 11,9% cho attention ở lần đọc cuối. Đây là phân rã một chỉ số thứ hạng. Chưa biết bao nhiêu phần có thể sửa được. [Dùng nhãn chọn patch](redraw_oracle.txt) cho +11,15 so với F và +15,12 so với chọn ngẫu nhiên cùng số ô. Con số này chỉ minh họa giá trị của thông tin không có khi suy luận.
- **Thu hẹp miền có thể làm tăng nhận nhầm.** Từ W0 sang mọi từ đơn, tỷ lệ trùng từ đầu giữa cặp cùng lớp giảm 34,48% xuống 12,42%, ở cặp khác lớp giảm 0,123% xuống 0,013%. Độ trùng trên cặp đúng tự nó không dự đoán được AP. Xem thêm [thứ tự ảnh nguồn trong lớp](source_order.md).
- **Mở rộng vốn từ có hai tác động trái chiều.** Với 17 lớp mà hai miền cùng ưu tiên một tên, hợp từ đồng đều gây mất 4,52 điểm so với W0. Với 8 lớp lệch, lợi 11,63. Ứng viên mới tăng 4,69 so với hợp ở nhóm đầu và 10,44 so với W0 ở nhóm sau. Hai nhóm chỉ được dùng khi phân tích.

## Độ bền của mức tăng

Trên đủ truy vấn, chênh với B1 **+9,21** [5,61, 13,25], với tích **+3,35** [0,62, 6,88]. Trên 25 lớp, 13 tăng, trung vị chỉ +0,066. Cân đều ảnh nguồn cho +3,45 [0,61, 7,15] so với tích. P@100 thấp hơn hợp từ đồng đều 0,28 điểm. Khoảng tin cậy dùng cùng mẫu bootstrap 25 lớp cho hai vế, 5.000 lượt, seed 42, giữ nguyên gallery. Chưa hiệu chỉnh cho quá trình tìm kiếm trên tập phát triển.

| Lớp | B1 × W0 | Hợp đều | Ứng viên | Đóng góp vào Δ mAP so tích |
|---|---:|---:|---:|---:|
|windmill|28,61|62,49|55,63|+1,140|
|volcano|47,99|80,77|78,98|+1,101|
|bell|34,77|59,93|50,33|+0,588|
|horse|94,18|84,21|91,78|−0,116|
|tree|71,48|57,72|69,03|−0,092|

Ba lớp đầu chiếm **84,6%** mức tăng so với tích. Cả ba đều đạt cao hơn với hợp từ đồng đều. Do đó chênh với hệ cũ ở chính ba lớp này chưa chứng minh giá trị của công thức mới. Tác dụng riêng của công thức phải đo chủ yếu ở khả năng hạn chế mất điểm khi từ vựng mở rộng.

Bỏ từng lớp khỏi thống kê truy vấn cho khoảng +2,30 đến +3,64. Khi tách riêng hai lớp đóng góp nhiều nhất, mức còn lại +1,20 [−0,04, 2,83]. Cùng phép kiểm tra cho D và sàng lọc bằng mạo từ lần lượt −1,25 và −0,94. Đây là chẩn đoán hậu nghiệm, không bớt một hàng gallery nào khi xếp hạng.

## Đối chiếu cơ chế với nghiên cứu trước

[CLIP-SBIR](https://arxiv.org/abs/2303.13440) học prompt và có phép học cho phân biệt chi tiết. [ClearCLIP](https://arxiv.org/abs/2407.12442) can thiệp đường residual, attention và FFN cuối để định vị. [TraceCLIP](https://arxiv.org/abs/2607.26107) tách đóng góp patch vào CLS. [Is CLIP Cross-Eyed?](https://arxiv.org/abs/2604.05971) nghiên cứu thiên lệch trung tâm do gộp thông tin. Các công trình này cung cấp bối cảnh để kiểm tra lỗi đọc patch. [I-JEPA](https://arxiv.org/abs/2301.08243) học dự đoán biểu diễn vùng từ ngữ cảnh và không được dùng như mô hình phụ. Không có số đối đầu trực tiếp với năm bài này trong bảng.

Đối thủ quan trọng về tính mới của ứng viên có tên là [positive-pair kernel tại ICLR 2023](https://arxiv.org/pdf/2210.01883#page=19). Biểu diễn chia căn prior đã có tiền lệ. Phép chia này giúp cải thiện so với đối chứng cùng hướng và chuẩn L1. Chưa thấy lợi ích đáng tin khi tìm ảnh nguồn so với W0. Chưa có cơ sở khẳng định đủ tính mới cho hội nghị top-tier.

## Tra cứu phép đo

[Tương tác khi xếp hạng](route_factor.md) · [Thang đo](route_offset.md) · [Cặp sai kéo dài](route_xor.md) · [Đổi truy vấn tự nhiên](role_exchange.md) · [Đối chứng theo nguồn](role_peer.md) · [Hướng của patch](redraw_span.md) · [Hướng phân biệt lớp](redraw_contrast.md) · [Đích từng photo](role_specific.md)

[Tách đường qua MLP](route_mediation.md) · [Đảo chiều và toàn bộ từ](route_symmetric.md) · [Đo lại bằng AP](route_mediated_ap.md)

[Chênh giữa hai miền](route_asymmetry.md) · [Hai tên đầu](route_reversal.md) · [Can thiệp attention](ordered_spatial.md) · [Tác động đến CLS](route_delivery.md)

[Trần xác suất tên](choice_bound.md) · [Cùng tên qua nhiều bản vẽ](redraw_name.md) · [Đọc 49 patch và chuyển tên](route_transfer.md)

[Kết luận và tiêu chí chọn hướng](assignment_findings.md) · [Giới hạn khi chỉ sửa ảnh nguồn](source_budget.md) · [12 block](direction_layers.md) · [Hai tên khác nghĩa](event_names.md) · [Tổn thất AP](event_cross.md)

[Khôi phục CLS](code_inverse.md) · [Một tên chi phối](code_dominance.md) · [Đối chứng cùng điểm](event_pair.md) · [Tập hai tên](distinct_pair.md)

[Chẩn đoán lỗi lặp và chuyển miền](transfer_audit.md) · [Can thiệp xác suất](refine_swap.md) · [Đối chứng ảnh nguồn](native_prediction.md) · [MVP cùng mức thông tin](equal_info.md)

[Đối chứng cùng hướng và ảnh nguồn](refine_audit.md) · [Phụ thuộc tên đúng](refine_pivotal.md) · [API và cách tái lập](refine_replay.md)

[Thành phần chéo CLS và patch](role_null.md) cho một hướng giúp chọn đúng ở [biên z](role_boundary.md), chênh thắng trừ hỏng +21,60 điểm phần trăm. [MVP chỉ dùng hướng này](role_tangent.md) đạt 60,41 mAP, kém 3,58 điểm so đối chứng trực tiếp. Loại. Giữ nguyên RGB và đầu vào chuẩn OpenAI CLIP cho tất cả phép thử mới.

[Kiểm tra đầu vào](role_rgb_exact.md) tái lập đúng từng phần tử CLS và fixed-prefix từ RGB của 31.279 ảnh theo chuẩn hóa trên GPU. [Đo tác động lên AP](role_crosscost.md) cho thấy 60,21% thiệt hại khi thay z bằng hướng tiếp tuyến đến từ ảnh sai vượt hơn nửa số ảnh đúng, so với 3,96% khi chỉ loại hướng CLS khỏi Mq.

[Hai bản vẽ cùng chọn một ảnh](role_preference.md) giải thích 7,38 trong 7,45 điểm phần trăm giảm ở chỉ số phân biệt nguồn từ R sang z. [Kiểm tra cơ chế](role_concord.md) cho thấy khi một tên chi phối cả bốn tích, trong các lần cùng chọn, trừ đóng góp tên đó khiến cả hai cùng đổi ảnh 54,26% nhưng chỉ 12,03% cùng đúng.

[Hoán đổi đường truyền ở block cuối](role_splitpath.md) không xác nhận lỗi do riêng attention phía photo. Can thiệp ở sketch tăng khả năng chọn ảnh nguồn 0,36 điểm phần trăm, nhưng chỉ đổi +0,006 mAP.

[Phân rã mất AP](role_anova.md) trên toàn bộ Ext‑1 cho thấy 13,46 trên 21,99 điểm chi phí của z biến thiên giữa các bản vẽ cùng ảnh nguồn. [Đối chứng giữ kích thước nhóm](role_groupnull.md) cho kỳ vọng 14,90 điểm khi hoán vị liên kết nguồn trong lớp. Chưa xác định phần nào do nét vẽ, nội dung được chọn hay nhiễu của CLIP.

## Quy tắc đầu vào và kiểm chứng cơ chế

Mọi phương án dùng cùng một ảnh RGB theo đúng resize và chuẩn hóa GPU của benchmark. Không chuyển xám, trích biên, tạo thêm góc nhìn hay dùng tín hiệu tiền xử lý để chọn patch. CLIP ViT-B/32 đóng băng. Mỗi đặc trưng được tính độc lập từ một ảnh. Giữ mọi bản trùng trong gallery. Nhãn, ID nguồn và thứ tự toàn gallery chỉ phục vụ chấm và phân tích sau trích xuất.

[Kiểm tra riêng cho R](role_rgb_patch.txt) đã tái tạo đúng từng trọng số attention và vector value của 49 patch, 12 head trên toàn bộ 31.279 ảnh. Các ma trận chiếu và gain cũng khớp checkpoint gốc. [Kế hoạch](role_rgb_patch-plan.md) · [Mã kiểm tra](../../../experiments/ext1_pair_replay/role_rgb_patch.py) · [Tệp kết quả](role_rgb_patch.npz).

Mỗi MVP cần chỉ ra thành phần CLIP can thiệp, dấu hiệu lỗi dự đoán sẽ giảm, đối chứng giữ nguyên RGB và thay đổi duy nhất thành phần đó. Đo riêng lỗi đã sửa và lỗi mới gây ra, mAP và CI theo lớp. Báo tỷ lệ phân biệt ảnh nguồn riêng với kết quả truy hồi theo lớp.

[Tái lập trực tiếp từ RGB](role_rgb_api.md) cho R và z. R khớp từng AP, z có 28 truy vấn khác AP với chênh mAP 1,23 × 10⁻⁸ điểm. [Đối chứng](role_rgb_batch.txt) chỉ thay số hàng khi chiếu qua text tái hiện đúng sai khác. Để chạy role_rgb_batch, cần đặt role_anova_ref.npz vào audit như hướng dẫn cho role_anova.

[Đối chứng bản vẽ cùng nguồn và cận sửa đảo hạng](role_holdout.md)

[Thay đổi hướng và biên độ logits bên trong CLIP](role_angular.md) · [Đối chứng xếp hạng trên cùng RGB](role_crossangle.md)

## Quy tắc so sánh trên RGB, cập nhật 18/12/2026

Giữ cùng đầu vào RGB, resize, crop và chuẩn hóa theo benchmark cho mọi phương pháp và đối chứng. Không chuyển sang ảnh xám, tạo ảnh biên, đổi nền, augmentation hay TTA. Mọi can thiệp mới cần nêu rõ lỗi của CLIP, vị trí sửa trong biểu diễn và đối chứng trên cùng ảnh. Chỉ Ext‑1 phát triển. Mỗi ảnh độc lập, giữ tất cả ảnh trùng. Nhãn và ảnh cùng nguồn chỉ phục vụ phân tích sau khi chấm.

[Đã loại phép phân bổ sai phân hữu hạn qua MLP cuối](role_secant.md). Tái lập bằng các module role_angular, role_crossangle, role_weightcheck, role_secant sau khi có cache native18 và tensor fixed prefix như trên. Chạy các module cùng tên với hậu tố _report trên CPU sau khi tải các tệp NPZ vào đây. Các phép kiểm đối chiếu AP và P@100 từng lớp với các lần chạy trước. Không dùng phép đổi biên độ logits để tối ưu điểm.

[Đổi dấu MLP khi thay cách đọc](role_bridge.md) · [Đối chứng tuyến tính](role_link.md) · [Nguồn của thay đổi thứ hạng](role_jensen.md). Chạy theo thứ tự role_bridge, role_link và role_jensen trong cùng môi trường như role_secant. Các bảng chẩn đoán không thay điểm chính thức.

[Ghép cặp bất biến](role_assignment.md) · [MVP đã loại và cận trên thứ hạng](role_constrain.md). Thứ tự chạy GPU và _report CPU dùng cache native18 là role_assignment, role_chain, role_constrain, role_costgap, role_rankbound.

[Kiểm tra vai trò chuẩn hóa photo](role_normwrite.md) · role_normwrite và role_normwrite_report dùng cùng môi trường với role_bridge.

[MLP và ưu tiên chung](role_sharedwrite.md) · [Đối chứng tách thông tin nhãn khỏi ưu tiên chung trên R](role_classmean.md). Chạy role_sharedwrite sau role_normwrite, role_radialaxis và role_classmean sau role_secant rồi chạy _report tương ứng. Mọi trung bình trên nhiều sketch chỉ dùng để phân tích sau khi chấm.

[Phân rã tương tác giữa head](role_coaddress.md). Chạy role_coaddress sau role_classmean, rồi role_coaddress_report trên CPU.

[Tổng hợp đối chứng về MLP, xếp hạng và tương tác head](role_evidence.md).

[Tách value trước khi nhân attention](role_carrier.md). Bỏ phần chung giữa 49 patch làm giảm 1,639 mAP. Chạy role_carrier sau role_coaddress, rồi role_carrier_report.

[Tích chéo](role_mixed.md) và [đối chứng theo vị trí](role_orientation.md). Chạy role_mixed sau role_carrier, tiếp theo role_orientation và hai báo cáo _report tương ứng.

[Hướng chung của 12 head](role_headspan.md) trong tương tác theo vị trí cho 72,462 mAP so với 71,435 khi chỉ giữ phần trực giao. Cả hai đều chưa vượt R. Chạy role_headspan sau role_orientation rồi role_headspan_report.

[Tách tổng attention và chuẩn thông điệp](role_factor.md). Chạy role_factor sau role_headspan rồi role_factor_report.

[AP và chọn nguồn ở cùng bản vẽ](role_joint.md) dùng role_joint_report với các bảng đã lưu.

[Lỗi hai chiều trên một cặp photo](role_biflip.md). Chạy role_biflip sau role_preference, rồi role_biflip_loo và hai báo cáo _report.

[Độ ổn định theo lớp trên toàn Ext‑1](role_robust.md) · [Ghép cặp hai chiều](role_quadpath.md) · [Đối chứng thay bản vẽ](role_quadsibling.md). Thứ tự chạy GPU là role_quadpath rồi role_quadsibling, sau đó chạy các tệp _report tương ứng trên CPU. role_robust_report dùng các bảng AP đã lưu.

[So sánh trên cùng truy vấn ở mAP@all và mAP@200](role_depth.md). Hai phép đo dùng chung thứ hạng trên Ext‑1.

[Cận cho mọi tỷ lệ giữa hai nhóm từ và hai đối chứng](role_priorbound.md). Chạy lần lượt role_incidence, role_placebo, role_priorbound rồi các tệp _report trên CPU.

[Hình học và xếp hạng qua block cuối](role_geometry.md) · [Trừ đáp ứng CLS cô lập](role_wordbias.md). Chạy role_wordbias, role_geometry và role_frontier rồi các báo cáo _report.

[Phân rã thứ tự từ và MVP ngoại suy bị loại](role_spectrum.md). Chạy role_spectrum, role_vocaborder và role_transportstep, sau đó các tệp _report tương ứng.

[Kiểm tra từ đầu và từ điển khuyết](role_wordpart.md) dùng role_wordfold, role_wordpart và role_conditioned.

[Kiểm tra giả thuyết hai tên trên một photo](role_inclusion.md) dùng role_inclusion rồi role_inclusion_report. MVP đã bị loại.

[Thứ tự từ của từng miền](role_orderdomains.md). Chạy role_orderdomains rồi role_orderdomains_report.

[Kiểm soát quần thể đối chứng](role_poolrank.md) · Chạy `role_substitute`, `role_balancedwords`, `role_poolrank`, `role_poolrank_strict`, `role_poolcontrols` rồi các mô-đun `_report` tương ứng. Hai lần đếm hạng dùng chung `role_poolrank_report`. Xem thêm [độ phủ theo lớp](role_robust.md) và [kết quả cấu hình khóa](../z-transfer/README.md).

[Phân biệt tâm chung và chênh lệch tâm](role_common.md) · [Đối chứng thứ tự](role_orderbank.md) · Chạy `role_orderpartial_report` và `role_orderbalance_report` trên số liệu đã lưu.
