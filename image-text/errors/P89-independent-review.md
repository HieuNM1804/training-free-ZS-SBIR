# P89 · Lỗi CLIP và Z có trùng đến từng ảnh sai?

24/12/2026 · [P86](../.method-worktrees/shared-prompt-error/docs/results/one-sketch/pilot86.md) kiểm tra lỗi chung chiếm hơn nửa phần AP mất sau 200. Ngưỡng này có thể đạt chỉ vì ảnh đúng quá khó. Với 10 ảnh sai cùng lớp, 8 vượt ảnh đúng ở CLIP và 6 ở Z, ít nhất 4/6 lỗi Z trùng CLIP với mọi cách ghép ID. Hoán vị đều cho kỳ vọng 4,8/6. Đây là ví dụ giả, chưa biết mức nền trên Ext-1. Giữ tiêu chí P86 và kiểm tra riêng phần vượt nền.

**Đối chứng sau truy hồi.** Giữ q, mọi ảnh đúng p, bảng Z và điểm KD của mỗi p. Hoán vị đều điểm CLIP giữa các ID ảnh sai trong từng lớp c, cho phép điểm cố định. Dùng chung một hoán vị cho mọi p của q. Với N ảnh lớp c, gọi C và Zc là số ảnh vượt p nghiêm ngặt theo từng bảng, H là số vượt ở cả hai. Mỗi ID vượt theo Z có xác suất C/N vượt theo CLIP nên E[H] = C·Zc/N, kể cả khi có hòa. Giới hạn H từ max(0,C+Zc−N) đến min(C,Zc). Ô bão hòa không phân biệt được ID.

Dùng hạng r của p trong thứ tự KD toàn bảng Z, R là số ảnh đúng. Với r>200, cộng H/(rR) thành A, cộng C·Zc/(N rR) thành B qua p,c. D là tổng phần AP mất sau 200 của P86, gồm cả hòa Z đứng trước p. Báo riêng hòa như P86. Báo ΣA/ΣD, ΣB/ΣD và 100·Σ(A−B)/số sketch theo điểm AP. Giả thuyết trùng ID vượt nền cần cận dưới 95% của chỉ số cuối dương, bootstrap ghép 25 lớp sketch 10.000 lần seed 42, giữ cả lớp, kiểm tra bỏ từng lớp. Nếu không đạt, chưa đủ bằng chứng. Thay c bằng toàn bộ ảnh sai để xem đóng góp của việc cùng nhầm lớp.

**Triển khai.** Lấy A,D từ `loss` của P86. [Bộ đếm](../.method-worktrees/shared-prompt-error/experiments/one_sketch/diagnostics.py) đã gộp `joint` theo dải nên thiếu tích từng p,c. Khi evaluator còn điểm, sắp tăng hai dãy điểm riêng từng lớp sai rồi lấy N trừ `searchsorted(..., side="right")` tại từng điểm p. Cộng B bằng float64, lưu theo q và dải. Không cần lấy mẫu hoán vị.

[P54](P54-nguon-va-loi.md) và [P55](P55-lop-sai.md) ghép các sketch theo lớp và lượng mực. Ở đây chỉ đổi ID ảnh sai trong lớp cho cùng sketch. Phần dư dương vẫn có thể do hai bảng dùng chung đặc trưng hoặc một ảnh thường có điểm cao. Chưa xác định nguyên nhân, chưa ước lượng AP có thể lấy lại.
