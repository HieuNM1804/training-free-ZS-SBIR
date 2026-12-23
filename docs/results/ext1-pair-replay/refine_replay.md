# Chạy lại và kiểm tra ranh giới dữ liệu

Ext‑1 · Kaggle T4 · research/lexical-refinement-invariance trên e04f01ef. [Đầu đọc độc lập](../../../experiments/ext1_pair_replay/refine_descriptor.py) · [Kiểm tra đại số](../../../experiments/ext1_pair_replay/check_refine.py) · [Kiểm tra GPU](../../../experiments/ext1_pair_replay/refine_replay.py) · [Thử nghiệm chính](refine_measure.md)

## Tạo đặc trưng

Đầu vào cho mỗi ảnh là vector 512 chiều đã chuẩn hóa từ encoder ảnh OpenAI CLIP ViT-B/32. Chuẩn bị text một lần với cùng checkpoint float32 ở chế độ eval, tắt gradient và TF32. Danh sách 601 từ và ID của tokenizer đã khóa bằng SHA‑256. Câu cho từng miền cố định. Không thu thập dữ liệu gallery hay nhãn lớp khi tạo vector. Một phiên inference thực tế chỉ cần đầu đọc sau.

```python
from experiments.ext1_pair_replay.refine_descriptor import ReferenceMeasure

model = ReferenceMeasure.from_clip_text(clip)
q = model.descriptor(sketch_unit, "sketch")
g = model.descriptor(photo_units, "photo")
scores = q @ g.T
```

Mỗi dòng trong photo_units được xử lý độc lập. Có thể chia batch 512 hàng như thí nghiệm. Không chuẩn hóa tiếp z vì hệ số vô hướng theo từng photo là một phần của giả thuyết. Tên vai trò chỉ định template. Mỗi ảnh dùng một lần encoder trong mỗi lần suy luận. Tách việc chạy lại các điều kiện đối chứng khỏi inference.

## Dữ liệu tái lập

Trong thư mục làm việc sạch của phiên Kaggle, mã trong repository nằm ở thư mục gốc và dùng đúng đường dẫn dữ liệu trong [stage_ext1](../../../experiments/ext1_visual_error_audit/stage_ext1.py). Tệp results/zero.json là bản sao manifest của docs/results/ext1-visual-error-audit/results/zero.json. Các bước sau dựng đặc trưng tham chiếu, so đầu đọc cũ và chấm toàn bộ Ext‑1. Bước capture chỉ kiểm tra đầu vào cố định. Không dùng 4.096 ảnh seen.

```bash
python -m experiments.ext1_visual_error_audit.stage_ext1
python -m experiments.ext1_visual_error_audit.capture sketch
python -m experiments.ext1_visual_error_audit.capture photo
python -m experiments.ext1_pair_replay.native_support
python -m experiments.ext1_pair_replay.support_split
python -m experiments.ext1_pair_replay.refine_measure
python -m experiments.ext1_pair_replay.refine_control
python -m experiments.ext1_pair_replay.refine_baseline
python -m experiments.ext1_pair_replay.refine_audit
python -m experiments.ext1_pair_replay.refine_pivotal
python -m experiments.ext1_pair_replay.refine_scale
python -m experiments.ext1_pair_replay.refine_side
python -m experiments.ext1_pair_replay.refine_replay
python -m experiments.ext1_pair_replay.refine_recurrence
python -m experiments.ext1_pair_replay.refine_ambiguity
python -m experiments.ext1_pair_replay.refine_swap
python -m experiments.ext1_pair_replay.decision_distance
python -m experiments.ext1_pair_replay.opposite_text
python -m experiments.ext1_pair_replay.native_prediction
python -m experiments.ext1_pair_replay.information_state
python -m experiments.ext1_pair_replay.equal_info
python -c "from experiments.ext1_visual_error_audit.mvp.freeze import freeze; freeze('sketch'); freeze('photo')"
python -m experiments.ext1_pair_replay.code_pair
python -m experiments.ext1_pair_replay.code_inverse
python -m experiments.ext1_pair_replay.code_precision
python -m experiments.ext1_pair_replay.code_dominance
python -m experiments.ext1_pair_replay.event_pair
python -m experiments.ext1_pair_replay.distinct_pair
python -m experiments.ext1_pair_replay.event_cross
python -m experiments.ext1_pair_replay.event_names_precise
python -m experiments.ext1_pair_replay.shape_trace
python -m experiments.ext1_pair_replay.direction_layers
python -m experiments.ext1_pair_replay.source_budget
python -m experiments.ext1_pair_replay.opposing_margin
python -m experiments.ext1_pair_replay.choice_bound
python -m experiments.ext1_pair_replay.route_transfer
python -m experiments.ext1_pair_replay.route_totals
python -m experiments.ext1_pair_replay.route_reversal
python -m experiments.ext1_pair_replay.ordered_spatial
python -m experiments.ext1_pair_replay.route_delivery
python -m experiments.ext1_pair_replay.route_mediation
python -m experiments.ext1_pair_replay.route_symmetric
python -m experiments.ext1_pair_replay.route_mediated_ap
python -m experiments.ext1_pair_replay.route_factor
python -m experiments.ext1_pair_replay.route_offset
python -m experiments.ext1_pair_replay.route_xor
python -m experiments.ext1_pair_replay.role_exchange
python -m experiments.ext1_pair_replay.role_peer
python -m experiments.ext1_pair_replay.redraw_span
python -m experiments.ext1_pair_replay.redraw_contrast
python -m experiments.ext1_pair_replay.role_specific
python -m experiments.ext1_pair_replay.role_crossed
python -m experiments.ext1_pair_replay.role_null
python -m experiments.ext1_pair_replay.role_boundary
python -m experiments.ext1_pair_replay.role_tangent
python -m experiments.ext1_pair_replay.role_rgb_exact
python -m experiments.ext1_pair_replay.role_rgb_patch
python -m experiments.ext1_pair_replay.role_rgb_api
python -m experiments.ext1_pair_replay.role_rgb_batch
python -m experiments.ext1_pair_replay.role_tilt
python -m experiments.ext1_pair_replay.role_ceiling
python -m experiments.ext1_pair_replay.role_winner_v2
python -m experiments.ext1_pair_replay.role_sides
python -m experiments.ext1_pair_replay.role_allpairs
python -m experiments.ext1_pair_replay.role_origin
python -m experiments.ext1_pair_replay.role_holdout
python -m experiments.ext1_pair_replay.role_crosscost
python -m experiments.ext1_pair_replay.role_preference
python -m experiments.ext1_pair_replay.role_concord
python -m experiments.ext1_pair_replay.role_splitpath
python -m experiments.ext1_pair_replay.role_anova
```

Các kết quả lưu trong results ở máy GPU. Đường dẫn báo cáo CPU là docs/results/ext1-pair-replay trong worktree. Báo cáo CPU đối chiếu dữ liệu đã lưu ở đây, gồm cả các mốc từ lượt trước. Không ghi đè tệp cũ nếu checksum khác. Một phiên GPU mới có thể khác byte dù mô hình giống nhau. Cần xem từng tensor, từng truy vấn và cận đồng hạng nếu có khác biệt.

```bash
python -m experiments.ext1_pair_replay.check_refine
python -m experiments.ext1_pair_replay.refine_measure_report
python -m experiments.ext1_pair_replay.refine_audit_report
python -m experiments.ext1_pair_replay.refine_pivotal_report
python -m experiments.ext1_pair_replay.refine_scale_report
python -m experiments.ext1_pair_replay.refine_side_report
python -m experiments.ext1_pair_replay.refine_replay_report
python -m experiments.ext1_pair_replay.refine_recurrence_report
python -m experiments.ext1_pair_replay.refine_ambiguity_report
python -m experiments.ext1_pair_replay.refine_swap_report
python -m experiments.ext1_pair_replay.decision_distance_report
python -m experiments.ext1_pair_replay.opposite_text_report
python -m experiments.ext1_pair_replay.native_prediction_report
python -m experiments.ext1_pair_replay.information_state_report
python -m experiments.ext1_pair_replay.equal_info_report
python -m experiments.ext1_pair_replay.code_inverse_report
python -m experiments.ext1_pair_replay.code_precision_report
python -m experiments.ext1_pair_replay.code_dominance_report
python -m experiments.ext1_pair_replay.event_pair_report
python -m experiments.ext1_pair_replay.distinct_pair_report
python -m experiments.ext1_pair_replay.event_cross_report
python -m experiments.ext1_pair_replay.check_code
python -m experiments.ext1_pair_replay.event_names_report
python -m experiments.ext1_pair_replay.direction_layers_report
python -m experiments.ext1_pair_replay.source_budget_report
python -m experiments.ext1_pair_replay.opposing_margin_report
python -m experiments.ext1_pair_replay.choice_bound_report
python -m experiments.ext1_pair_replay.redraw_name_report
python -m experiments.ext1_pair_replay.route_transfer_report
python -m experiments.ext1_pair_replay.check_route
python -m experiments.ext1_pair_replay.route_reversal_report
python -m experiments.ext1_pair_replay.route_asymmetry_report
python -m experiments.ext1_pair_replay.check_ordered
python -m experiments.ext1_pair_replay.ordered_spatial_report
python -m experiments.ext1_pair_replay.route_delivery_report
python -m experiments.ext1_pair_replay.route_mediation_report
python -m experiments.ext1_pair_replay.route_symmetric_report
python -m experiments.ext1_pair_replay.route_mediated_ap_report
python -m experiments.ext1_pair_replay.route_factor_report
python -m experiments.ext1_pair_replay.route_offset_report
python -m experiments.ext1_pair_replay.route_xor_report
python -m experiments.ext1_pair_replay.role_exchange_report
python -m experiments.ext1_pair_replay.role_peer_report
python -m experiments.ext1_pair_replay.redraw_span_report
python -m experiments.ext1_pair_replay.redraw_contrast_report
python -m experiments.ext1_pair_replay.role_specific_report
python -m experiments.ext1_pair_replay.role_crossed_report
python -m experiments.ext1_pair_replay.role_null_report
python -m experiments.ext1_pair_replay.role_boundary_report
python -m experiments.ext1_pair_replay.role_tangent_report
python -m experiments.ext1_pair_replay.role_rgb_exact_report
python -m experiments.ext1_pair_replay.role_rgb_patch_report
python -m experiments.ext1_pair_replay.role_rgb_api_report
python -m experiments.ext1_pair_replay.role_rgb_batch_report
python -m experiments.ext1_pair_replay.role_tilt_report
python -m experiments.ext1_pair_replay.role_ceiling_report
python -m experiments.ext1_pair_replay.role_winner_v2_report
python -m experiments.ext1_pair_replay.role_sides_report
python -m experiments.ext1_pair_replay.role_allpairs_report
python -m experiments.ext1_pair_replay.role_origin_report
python -m experiments.ext1_pair_replay.role_holdout_report
python -m experiments.ext1_pair_replay.role_crosscost_report
python -m experiments.ext1_pair_replay.role_preference_report
python -m experiments.ext1_pair_replay.role_concord_report
python -m experiments.ext1_pair_replay.role_splitpath_report
python -m experiments.ext1_pair_replay.role_anova_report
python -m experiments.ext1_pair_replay.role_groupnull_report
python -m experiments.ext1_pair_replay.check_route_factor
python -m experiments.ext1_pair_replay.check_role_null
python -m experiments.ext1_pair_replay.check_role_anova
python -m experiments.ext1_pair_replay.check_role_ceiling
python -m experiments.ext1_pair_replay.check_role_winner_v2
python -m experiments.ext1_pair_replay.native_selection_report
python -m experiments.ext1_pair_replay.ext1_status_report
```

Các phép kiểm tra riêng với ảnh nguồn, trừ từ, hoán vị prior và cực trị điểm hòa chỉ là phân tích. Không có bước nào được ghép vào đầu đọc độc lập.

## Kết quả tái lập

Trong phiên T4 mới, lần gọi đầu cho đối chứng dừng ở bước import do thư mục tạm chưa có mã phụ thuộc. Dựng lại đúng dữ liệu Ext‑1 từ manifest và chạy lại. SHA‑256 của bộ đặc trưng CLIP từ ảnh và text là 22f4f058e6841003540510c5fc6ba96361ccd4431c270ebfd692064ebade5a11. Tệp kết quả của [B1, W0 và N](native_support.npz) tái lập đúng từng byte. Mô hình, nội dung token, thứ tự và số lượng ảnh giữ nguyên.

[Kiểm tra adapter trên GPU](refine_replay.txt) dùng [đầu ra thô](refine_replay.npz) và [kiểm tra CPU](../../../experiments/ext1_pair_replay/refine_replay_report.py). Dùng hai bảng text đã dựng lại từ CLIP, API trả đúng các vector của mã MVP trên toàn bộ 31.279 ảnh với batch 512. Chạy riêng hàng đầu mỗi batch có sai số tuyệt đối lớn nhất 1,03 × 10⁻⁶ cho sketch và 1,43 × 10⁻⁶ cho photo. Phép thử này so descriptor trên cùng cache và chưa chạy từng ảnh một cho cả tập. Hàm dựng câu của API được kiểm tra riêng trên CPU bằng encoder giả để so 66.952 dãy token. Lượt dựng lại text trên GPU dùng mã gốc native_support.

[Kiểm tra đầu vào](role_rgb_exact.md) tái lập đúng từng phần tử CLS và fixed-prefix từ RGB của 31.279 ảnh theo chuẩn hóa trên GPU. [Đo tác động lên AP](role_crosscost.md) cho thấy 60,21% thiệt hại khi thay z bằng hướng tiếp tuyến đến từ ảnh sai vượt hơn nửa số ảnh đúng, so với 3,96% khi chỉ loại hướng CLS khỏi Mq.

[Hai bản vẽ cùng chọn một ảnh](role_preference.md) giải thích 7,38 trong 7,45 điểm phần trăm giảm ở chỉ số phân biệt nguồn từ R sang z. [Kiểm tra cơ chế](role_concord.md) cho thấy khi một tên chi phối cả bốn tích, trong các lần cùng chọn, trừ đóng góp tên đó khiến cả hai cùng đổi ảnh 54,26% nhưng chỉ 12,03% cùng đúng.

[Hoán đổi đường truyền ở block cuối](role_splitpath.md) không xác nhận lỗi do riêng attention phía photo. Can thiệp ở sketch tăng khả năng chọn ảnh nguồn 0,36 điểm phần trăm, nhưng chỉ đổi +0,006 mAP.

Trước khi chạy role_anova trên GPU, chép [tệp đối chiếu AP](role_anova_ref.npz) vào audit/role_anova_ref.npz của thư mục làm việc Kaggle. Tệp chỉ dùng xác minh sai số sau khi xếp hạng.

[Phân rã mất AP](role_anova.md) trên toàn bộ Ext‑1 cho thấy 13,46 trên 21,99 điểm chi phí của z biến thiên giữa các bản vẽ cùng ảnh nguồn. [Đối chứng giữ kích thước nhóm](role_groupnull.md) cho kỳ vọng 14,90 điểm khi hoán vị liên kết nguồn trong lớp. Chưa xác định phần nào do nét vẽ, nội dung được chọn hay nhiễu của CLIP.

## Quy tắc đầu vào và kiểm chứng cơ chế

Mọi phương án dùng cùng một ảnh RGB theo đúng resize và chuẩn hóa GPU của benchmark. Không chuyển xám, trích biên, tạo thêm góc nhìn hay dùng tín hiệu tiền xử lý để chọn patch. CLIP ViT-B/32 đóng băng. Mỗi đặc trưng được tính độc lập từ một ảnh. Giữ mọi bản trùng trong gallery. Nhãn, ID nguồn và thứ tự toàn gallery chỉ phục vụ chấm và phân tích sau trích xuất.

[Kiểm tra riêng cho R](role_rgb_patch.txt) đã tái tạo đúng từng trọng số attention và vector value của 49 patch, 12 head trên toàn bộ 31.279 ảnh. Các ma trận chiếu và gain cũng khớp checkpoint gốc. [Kế hoạch](role_rgb_patch-plan.md) · [Mã kiểm tra](../../../experiments/ext1_pair_replay/role_rgb_patch.py) · [Tệp kết quả](role_rgb_patch.npz).

Mỗi MVP cần chỉ ra thành phần CLIP can thiệp, dấu hiệu lỗi dự đoán sẽ giảm, đối chứng giữ nguyên RGB và thay đổi duy nhất thành phần đó. Đo riêng lỗi đã sửa và lỗi mới gây ra, mAP và CI theo lớp. Báo tỷ lệ phân biệt ảnh nguồn riêng với kết quả truy hồi theo lớp.

[Tái lập trực tiếp từ RGB](role_rgb_api.md) cho R và z. R khớp từng AP, z có 28 truy vấn khác AP với chênh mAP 1,23 × 10⁻⁸ điểm. [Đối chứng](role_rgb_batch.txt) chỉ thay số hàng khi chiếu qua text tái hiện đúng sai khác. Để chạy role_rgb_batch, cần đặt role_anova_ref.npz vào audit như hướng dẫn cho role_anova.

[Thay đổi hướng và biên độ logits bên trong CLIP](role_angular.md) · [Đối chứng xếp hạng trên cùng RGB](role_crossangle.md)

## Quy tắc so sánh trên RGB, cập nhật 18/12/2026

Giữ cùng đầu vào RGB, resize, crop và chuẩn hóa theo benchmark cho mọi phương pháp và đối chứng. Không chuyển sang ảnh xám, tạo ảnh biên, đổi nền, augmentation hay TTA. Mọi can thiệp mới cần nêu rõ lỗi của CLIP, vị trí sửa trong biểu diễn và đối chứng trên cùng ảnh. Chỉ Ext‑1 phát triển. Mỗi ảnh độc lập, giữ tất cả ảnh trùng. Nhãn và ảnh cùng nguồn chỉ phục vụ phân tích sau khi chấm.

[Đã loại phép phân bổ sai phân hữu hạn qua MLP cuối](role_secant.md). Tái lập bằng các module role_angular, role_crossangle, role_weightcheck, role_secant sau khi có cache native18 và tensor fixed prefix như trên. Chạy các module cùng tên với hậu tố _report trên CPU sau khi tải các tệp NPZ vào đây. Các phép kiểm đối chiếu AP và P@100 từng lớp với các lần chạy trước. Không dùng phép đổi biên độ logits để tối ưu điểm.

[Đổi dấu MLP khi thay cách đọc](role_bridge.md) · [Đối chứng tuyến tính](role_link.md) · [Nguồn của thay đổi thứ hạng](role_jensen.md). Chạy theo thứ tự role_bridge, role_link và role_jensen trong cùng môi trường như role_secant. Các bảng chẩn đoán không thay điểm chính thức.

[Ghép cặp bất biến](role_assignment.md) · [MVP đã loại và cận trên thứ hạng](role_constrain.md). Thứ tự chạy GPU và _report CPU dùng cache native18 là role_assignment, role_chain, role_constrain, role_costgap, role_rankbound.

[Kiểm tra vai trò chuẩn hóa photo](role_normwrite.md) · role_normwrite và role_normwrite_report dùng cùng môi trường với role_bridge.

[MLP và ưu tiên chung](role_sharedwrite.md) · [Đối chứng tách thông tin nhãn khỏi ưu tiên chung trên R](role_classmean.md). Chạy role_sharedwrite sau role_normwrite, role_radialaxis và role_classmean sau role_secant rồi chạy _report tương ứng. Mọi trung bình trên nhiều sketch chỉ dùng để phân tích sau khi chấm.

[Phân rã tương tác giữa head](role_coaddress.md). Chạy role_coaddress sau role_classmean, rồi role_coaddress_report trên CPU.

[Đối chứng theo lớp photo](role_classmean.md) dùng role_partition sau role_classmean và role_partition_report trên CPU.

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
