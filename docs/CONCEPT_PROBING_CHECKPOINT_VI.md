# Checkpoint: concept probing chưa tạo method khả thi

Lượt này có tiến triển thực nghiệm: triển khai một cơ chế can thiệp theo khái niệm, phát hiện sai lệch construction, chứng minh và kiểm chứng cách sửa đại số, rồi chạy lại cùng pilot. Kết quả vẫn âm; không chọn ứng viên này làm contribution và không đạt mục tiêu +4–5 mAP.

| Primary, 256 query seed 42 mỗi split | Ext-1 ΔmAP | Ext-2 ΔmAP@200 |
|---|---:|---:|
| Concept evidence, preimage xấp xỉ | -10,2379 | -9,0056 |
| Concept evidence, preimage chính xác | -5,7215 | -2,7119 |

Hai pilot cùng 601 concept, full gallery, CLIP ViT-B/32 và white reference. Bản chính xác vẫn không vượt đối chứng tráo donor/concept. Không tune thêm nullspace, tầng, reference hoặc temperature; không chạy TU. Không gộp với KNN, weighting, fusion hoặc attention trick để tuyên bố nguyên lý mới.

Điều được chứng minh: có thể dựng state bảo toàn mean/std native và chiếu đúng về concept qua LayerNorm affine và projection, không gradient/training. Điều chưa được chứng minh: state đó nằm trong phân phối hoạt hóa mà block cuối có thể diễn giải như một giả thuyết đối tượng. Tính đúng của preimage không đủ cho tính đúng của semantic intervention. Không suy rộng thất bại này thành phủ định mọi can thiệp semantic.

Mọi phép tính trên Kaggle offline hai T4; local chỉ sửa nguồn, gửi job, kiểm tra checksum và lưu artifact. Model eval, inference_mode, requires_grad false và hash parameters bất biến. Shared reader khớp full-block; null/reference identity và batch independence đã kiểm tra. Replay AP/P từng query sai số 0 cho toàn bộ điều kiện. [Integrity cuối](results/exact-probe/final-integrity.json) xác minh lại nguồn và evidence hashes; lúc kiểm tra chỉ còn notebook PID 50 giữ bộ nhớ GPU.

[Pilot ban đầu](CONCEPT_PROBING_RESULTS_VI.md), [kiểm chứng preimage](PREIMAGE_FEASIBILITY_RESULTS_VI.md), [pilot đã sửa](EXACT_PROBE_RESULTS_VI.md). Commits local `6a39d6e`, `92f9285`, `c215d96`; không push. Posterior tensors lớn vẫn được lưu tại Kaggle. Hướng thay thế chưa được khóa; goal giữ active với mục tiêu ban đầu, không đánh dấu complete hoặc blocked.
