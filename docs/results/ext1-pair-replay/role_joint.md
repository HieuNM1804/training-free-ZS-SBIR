# AP tăng và nhận diện nguồn giảm có tập trung ở cùng bản vẽ?

18/12/2026 · research/within-source-tradeoff · 4922e206 · chỉ Sketchy Ext‑1 phát triển. CPU đọc các kết quả T4 đã lưu. [Kế hoạch](role_joint-plan.md) · [Mã](../../../experiments/ext1_pair_replay/role_joint_report.py) · [Bảng](role_joint.txt) · [R](radial.npz) · [z, h và W₀](refine_audit.npz)

Với mỗi bản vẽ, so z với từng đối chứng. A chỉ AP tăng, B chỉ tỷ lệ chọn đúng nguồn giảm khi so với 99 photo nguồn khác cùng lớp. Kỳ vọng hoán vị là trung bình tích hai tần suất trong từng nhóm bản vẽ cùng nguồn. Mọi truy vấn có trọng số như nhau, khác [phân tích cân bằng nguồn](role_preference.md). Chỉ dùng nhãn sau chấm.

| So với | A % | B % | Cả hai % | Hoán vị % | Hiệu điểm phần trăm và CI95 |
|---|---:|---:|---:|---:|---:|
| R |73,15|58,90|43,30|43,35|−0,056 [−0,277, 0,146]|
| h |81,63|38,16|30,57|30,60|−0,033 [−0,261, 0,184]|
| W₀ |53,47|42,18|22,39|22,43|−0,042 [−0,213, 0,135]|

So R, 6.139/14.179 truy vấn có cả hai biến cố. Tương quan giữa hai thay đổi sau trừ trung bình theo ảnh nguồn là −0,0274 [−0,0544, 0,0004]. Đổi mọi hòa của z thành thắng hoặc thua vẫn cho CI hiệu tần suất chứa 0. Không đạt hai điều kiện trong kế hoạch. Chưa đủ bằng chứng quy mất phân biệt nguồn cho chính những bản vẽ cải thiện AP. Kết quả không chứng minh độc lập. Với h cùng hướng, z tăng cả mAP 3,420 lẫn phân biệt nguồn 1,027 điểm phần trăm. Tất cả CI lấy 5.000 lượt ghép 25 lớp, seed 42.
