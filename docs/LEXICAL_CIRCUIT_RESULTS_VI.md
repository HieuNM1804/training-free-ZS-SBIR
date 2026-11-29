# Loại circuit đọc chữ không cải thiện ZS-SBIR

**Kết luận:** loại ứng viên. Có thể xác định một nhóm head truyền tín hiệu từ vựng bằng forward-only, nhưng loại chúng không sửa lỗi retrieval sketch. Đây là đối chứng novelty thấp lấy động lực từ [Dyslexify](https://github.com/lowlorenz/dyslexify), không tái lập pipeline huấn luyện probe của bài gốc.

## Nhận diện và kiểm tra cơ chế

Đo từng head trong 144 head của CLIP ViT-B/32 trên 64 từ công khai seed 42 và bản đảo chữ cái tương ứng. Điểm chọn là mức giảm margin từ đúng ở ảnh chữ thật trừ mức giảm ở ảnh đảo chữ; không dùng nhãn benchmark. Bốn head được khóa trước khi chấm SBIR, chỉ số từ 0: **(8,4), (11,8), (11,1), (11,0)**. Đối chứng ngẫu nhiên cùng số head mỗi tầng: (8,11), (11,3), (11,2), (11,7). Hash lựa chọn `812ac9a31b542211a8e3831130fb404cc7d2bc386748674500b5e720ef21c198`.

Trên 537 từ không tham gia lựa chọn, top-1 nhận dạng từ giảm từ **94,2272%** xuống **59,5903%** khi loại head đã chọn, so với **91,8063%** khi loại nhóm ngẫu nhiên. Điều này hỗ trợ vai trò đọc chữ của nhóm đã chọn; không chứng minh chúng chỉ xử lý chữ hoặc hoàn toàn không mang thông tin đối tượng.

## Retrieval pilot

768 sketch seed 42 mỗi split, full gallery 17.100/12.552 ảnh, original+flip posterior mean, text/gallery bank giữ nguyên. Can thiệp chỉ ở phía query.

| Cấu hình | Ext-1 mAP | Δ | Ext-2 mAP@200 | Δ |
|---|---:|---:|---:|---:|
| Semantic baseline cache | 76,4591 | — | 71,6336 | — |
| Native FP32 replay | 76,4637 | +0,0046 | 71,6201 | -0,0135 |
| **Loại head đọc chữ** | **75,2741** | **-1,1850** | **70,5413** | **-1,0922** |
| Loại head ngẫu nhiên cùng tầng | 72,8588 | -3,6003 | 68,8310 | -2,8026 |

Nhóm đã chọn ít gây hại hơn đối chứng ngẫu nhiên nhưng vẫn kém baseline. Không dùng chênh lệch so với đối chứng bị suy yếu để tuyên bố cải thiện retrieval. Không tune số head, không đảo dấu can thiệp để tìm điểm, không chạy TU. Chưa đạt gate +2 mAP ở hai split, càng chưa đạt mục tiêu +4–5 và novelty.

## Kiểm chứng

Mọi số học, inference và chấm điểm chạy trên Kaggle offline hai T4. Tham số giữ nguyên hash, tất cả module eval, requires_grad false, inference_mode, không gradient/optimizer/training. Suffix replay so với full forward sai số tối đa 1,07e-6; tối ưu này chỉ bỏ phần tính lại prefix không thay toán học. Empty intervention và batch permutation sai số 0 trên sketch; singleton khác batch sai số 2,58e-7. Công thức head ablation trực tiếp khớp tới 7,16e-7 trong calibration. Không sửa output bias.

Recompute selection từ toàn bộ causal margins khớp; replay AP/P từng query cho cả ba điều kiện ở hai split sai số 0. [Artifacts](results/lexical-circuit/verification.json) gồm nguồn, manifest, calibration margins, lựa chọn, per-query AP/P và logs. Posterior lớn giữ tại `/kaggle/working/clip-rank/lexical-circuit-sbir-control/`. Archive SHA-256 `a1e0c0ad738eb24c895006ec0fd584526655d5c27a84038151635f625c0b8d83`.
