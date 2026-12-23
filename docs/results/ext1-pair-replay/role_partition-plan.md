# Định vị thiên lệch của R theo lớp photo

18/12/2026 · research/patch-head-dependence · e04f01ef40504c31c564b8cfdf6853175ac83488 · Kaggle T4 · Chẩn đoán chỉ trên Ext‑1 sau khi tính điểm R. Giữ nguyên CLIP, RGB, bản trùng. Không dùng các phép trừ hay nhóm tham chiếu làm phương pháp. [Kiểm tra trước](role_classmean.md).

Gọi m là trung bình điểm S từ 25 lớp sketch, cân đều lớp rồi nguồn. Phân rã trực giao theo gallery m = b + w với b là trung bình của m trong từng lớp photo. Tính hiệu ứng của b và w lên AP, P@100, phân biệt nguồn theo cả hai thứ tự trừ. Giữ nguyên bộ chấm. Giả thuyết ưu tiên của từng photo trong lớp chiếm phần lớn hiệu ứng. Giữ nếu hiệu ứng w trừ hiệu ứng b có CI95 dương, w tăng AP ở cả hai thứ tự và thắng nguồn tăng. Bootstrap ghép 25 lớp truy vấn 5.000 lần seed 42, giữ tham chiếu và gallery cố định. Tái lập từng lớp của R và S−m.
