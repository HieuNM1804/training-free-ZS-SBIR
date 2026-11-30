# Khả năng dựng preimage qua LayerNorm và projection

Phép chẩn đoán đại số chạy trên Kaggle offline, không training/gradient. Ba sketch và ba photo lấy bằng seed 42, mỗi state được kiểm tra với toàn bộ 601 concept hiện có. Không chấm retrieval hay dùng nhãn category trong construction.

Gộp ràng buộc projection và mean-zero thành hệ tuyến tính rank 513. Nghiệm minimum-norm cộng thành phần nullspace giữ hướng null của CLS native, rồi chọn độ dài để bảo toàn variance. Xử lý cả affine LayerNorm và epsilon. Chọn độ lớn output bằng 1 khi khả thi, nếu không dùng trung điểm khoảng nghiệm dương. Không tìm theo mAP.

| Kiểm tra | Sketch | Photo |
|---|---:|---:|
| Cosine thấp nhất với target | 0,999999821 | 0,999999821 |
| Sai số tương đối output cao nhất | 2,555e-6 | 2,564e-6 |
| Cosine trung bình construction cũ | 0,517783 | 0,499378 |
| Tỷ lệ output scale 1 khả thi | 98,8353% | 100% |

Đây là kiểm chứng preimage của readout, không chứng minh donor thuộc manifold hoạt hóa tự nhiên hay được block cuối diễn giải như một khái niệm. Pilot tiếp theo ở nhánh exact-concept-probing đã giảm 5,72/2,71 mAP và không vượt đối chứng tráo concept; do đó construction đúng về đại số không tạo method retrieval có hiệu quả.

Checkpoint parameters bất biến; eval/inference_mode và requires_grad false. [Bằng chứng số](results/preimage-feasibility/audit.json), nguồn và manifest cùng thư mục. Archive SHA-256 `2445b286179aeac0f21c5171b005f70a21a664f27c07ee460a0500836481c7c4`. Không công bố novelty từ phép pseudoinverse hay nghiệm nullspace. Mục tiêu method mới chưa đạt.
