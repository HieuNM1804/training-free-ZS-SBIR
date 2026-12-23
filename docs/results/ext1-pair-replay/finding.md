# Chọn đúng lớp và chọn đúng ảnh nguồn trên Sketchy Ext‑1

[Tương tác khi xếp hạng](route_factor.md) · [Thang đo](route_offset.md) · [Cặp sai kéo dài](route_xor.md) · [Đổi truy vấn tự nhiên](role_exchange.md) · [Đối chứng theo nguồn](role_peer.md) · [Hướng của patch](redraw_span.md) · [Hướng phân biệt lớp](redraw_contrast.md) · [Đích từng photo](role_specific.md)

[Tách đường qua MLP](route_mediation.md) · [Đảo chiều và toàn bộ từ](route_symmetric.md) · [Đo lại bằng AP](route_mediated_ap.md)

[Chênh giữa hai miền](route_asymmetry.md) · [Hai tên đầu](route_reversal.md) · [Can thiệp attention](ordered_spatial.md) · [Tác động đến CLS](route_delivery.md)

[Trần xác suất tên](choice_bound.md) · [Cùng tên qua nhiều bản vẽ](redraw_name.md) · [Đọc 49 patch và chuyển tên](route_transfer.md)

[Kết luận và tiêu chí chọn hướng](assignment_findings.md) · [Giới hạn khi chỉ sửa ảnh nguồn](source_budget.md) · [12 block](direction_layers.md) · [Hai tên khác nghĩa](event_names.md) · [Tổn thất AP](event_cross.md)

[Khôi phục CLS](code_inverse.md) · [Một tên chi phối](code_dominance.md) · [Đối chứng cùng điểm](event_pair.md) · [Tập hai tên](distinct_pair.md)

[Chẩn đoán lỗi lặp và chuyển miền](transfer_audit.md) · [Can thiệp xác suất](refine_swap.md) · [Đối chứng ảnh nguồn](native_prediction.md) · [MVP cùng mức thông tin](equal_info.md)

[Báo cáo kết quả](ext1_status.md) · [Can thiệp attention](content_measure.md) · [Đổi chéo](interchange.md) · [Thay tập từ](native_support.md) · [Trọng số từ](role_prior.md) · [Phân rã](support_split.md) · [Mạo từ](slot_support.md) · [Độ đo](refine_measure.md)

[Hình học nét](shape_trace.md) · [Vị trí ảnh nguồn](source_order.md) · [Thiết kế đổi chéo](interchange-plan.md)

[Lớp gây nhầm](paired_rivals.md) · [Theo block](paired_stage.md) · [Ô trắng](paired_depth.md) · [Ghép lớp sai](paired_prior.md) · [Tách phép đọc](paired_lift.md) · [Bỏ ô trắng](white_effect.md)

[Phân rã theo thứ hạng](radial_crossing.md) cho thấy 2,931 trong 3,367 điểm tăng liên quan tới ảnh sai thường gây nhầm ở các lớp khác.

[Moment bậc một đối xứng](radial.md) đạt 72,526 mAP. [Khoảng cách phân bố](mass_profile.md) và [phân tích lỗi](radial_loss.md) kiểm tra các giả thuyết trên Ext‑1.

[Tách độ lớn và thứ tự patch ở photo](mass_energy.md) cho hiệu ứng trung bình +2,209 và −0,198 mAP. C đối xứng đạt 72,041 trên Ext‑1.

[Khớp độ tập trung trên từng photo](mass_flat.md) cho thấy chênh 0,659 mAP còn lại ở 22/25 lớp tăng.

[Đối chứng hai miền trên cùng mã](mass_swap.md) cho 72,041 mAP khi dùng moment điều kiện trên cả hai miền. Hiệu ứng của phép chia theo attention lớn hơn ở photo.

[Kiểm tra cách đọc photo](bisector.md) cho 72,293 mAP với phép chiếu và 72,393 với đối chứng trung điểm. Chưa có lợi ích riêng của phép chiếu.

[Phản ứng riêng photo và đối chứng mức ưu tiên ban đầu](mass_self.md)

17/12/2026 · `research/conditional-patch-moment` · `e04f01ef40504c31c564b8cfdf6853175ac83488` · Kaggle Tesla T4. Chỉ tập phát triển, CLIP ViT‑B/32 đóng băng. Giữ đủ 14.179 sketch và 17.100 photo. Khoảng 95% bootstrap ghép 25 lớp, 5.000 mẫu, seed 42. Đây là kết quả thăm dò trên cùng một benchmark, chưa hiệu chỉnh đa kiểm định.

## Kết luận thực nghiệm

[Moment điều kiện](mass.md) đạt 71,633 mAP, tăng 2,474 [1,278, 3,730] so F zero-data. So mốc 69,389 dùng 4.096 ảnh seen, tăng 2,243 [−0,144, 4,776]. So Gram, tăng 0,449 [−0,055, 0,962]. Giữ quyết định loại. [MVP giao attention](receiver.md) cũng trượt với 69,912.

## Vị trí xảy ra đánh đổi

[Phân rã](mass_schur.md) tách moment C thành B hạng một khớp đáp ứng trên hướng f của fixed-prefix và phần dư E thỏa Ef=0 trước căn có dấu. Đổi B thành C tăng mAP từ 70,758 lên 71,633 nhưng giảm 0,446 điểm phần trăm tỷ lệ chọn ảnh nguồn trong cặp. [Kiểm soát thang đo](mass_path.md) và [loại phần âm](mass_sign.md) cho thấy không thể giải thích toàn bộ bằng phép bình phương hoặc dấu âm.

[Trên 123.750 cặp nguồn](mass_vote.md), xác suất hai sketch chọn cùng một photo tăng 1,664 điểm phần trăm. Phần ưu tiên chung đóng góp 1,368 điểm. Sau hiệu chỉnh tự ghép trên 123.651 cặp, phần chung tăng 1,495 [1,160, 1,903] và tăng ở cả 25 lớp. Tỷ lệ này không phải phần trăm mAP. [Kiểm tra ngoài cặp](mass_agree.md) không ủng hộ cách giải thích thuần theo lớp.

## Dự đoán thiên lệch từ một photo

[Đối chứng trên chính photo](mass_self.md) dự đoán mức tăng xác suất chọn ứng viên +1,079 điểm phần trăm ở hai nguồn đích, +1,040 ở 98 nguồn khác. Sau ghép trên vùng hỗ trợ chung còn +0,690 và +0,574. [Tách tử và chuẩn](mass_norm.md) chưa đủ phân biệt nguyên nhân. Không dùng chỉ số này để điều chỉnh điểm.

## Giới hạn diễn giải

Chưa xác định hình dạng, texture hay nền gây ưu tiên chung. Không có bằng chứng loại sạch phần dư sẽ cải thiện retrieval. Bỏ E trong đối chứng làm giảm mAP. Muốn tuyên bố đột phá cần một cơ chế độc lập từng ảnh vượt ngưỡng, duy trì phân biệt nguồn và qua đối chứng công bằng. [Bảng kết quả và các phương án đã loại](mechanism_summary.md).
