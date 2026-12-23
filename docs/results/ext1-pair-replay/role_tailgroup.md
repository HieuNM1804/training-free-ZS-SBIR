# Tên lớp đứng thấp nhưng nhóm chứa nó vẫn ảnh hưởng đến thứ hạng

23/12/2026 · Ext‑1 phát triển · `research/source-excluded-kernel` nền `4922e206`. Tính CPU trên điểm [bỏ nhóm từ](role_onepanel.md) và [logit cực đại](role_writepredict.md) đã lưu từ hai T4. B1 dùng 601 tên, Z dùng riêng 32.875 từ. Giữ nguyên 17.100 photo kể cả bản trùng. Đối chiếu nhãn lớp sau khi tính điểm, không dùng cho suy luận. Các hiệu dưới đây tính bằng **điểm AP bị mất trên nhóm đủ điều kiện**. Bootstrap ghép theo 25 lớp, 5.000 lần với seed 42, giữ hai phân hoạch cố định.

## Giữ nguyên hai tên đứng đầu

[Kế hoạch](role_tailgroup-plan.md) · [Mã](../../../experiments/ext1_pair_replay/role_tailgroup_report.py) · [Số liệu](role_tailgroup.txt). Cả hai lần chia từ điển thành 16 nhóm phải đặt tên đúng ngoài nhóm của hai tên đầu. Tính AP khi bỏ một nhóm khác, lấy đều các nhóm hợp lệ, trừ AP khi bỏ nhóm chứa tên lớp. Có 3.127 sketch B1 và 6.649 sketch Z. Hiệu +7,94 và +12,76. Trên cùng 2.312 sketch của 17 lớp, +7,64 và +15,02. Đối chứng dùng nhóm có tên lớp khác cho −0,13 và −0,14 trên mẫu từng hệ.

## Ghép cùng giá trị logit lớn nhất

[Thiết kế](role_tailpeak-plan.md) · [Mã](../../../experiments/ext1_pair_replay/role_tailpeak_report.py) · [Số liệu](role_tailpeak.txt) · [Kiểm tra](role_tailcheck-plan.md) · [Đếm trực tiếp](../../../experiments/ext1_pair_replay/role_tailcheck_report.py) · [Kết quả](role_tailcheck.txt). Cùng sketch, thay nhóm bị bỏ bằng nhóm ở phân hoạch kia có cùng giá trị logit lớn nhất và không chứa tên đúng. Không bỏ hai tên đầu. Dùng cả hai chiều rồi lấy đều sketch. Hiệu dương cho thấy mức logit cực đại của nhóm không đủ để dự đoán mất AP.

| Hệ | Sketch | Số lớp | Hiệu [95%] | Cân đều nguồn [95%] |
|---|---:|---:|---:|---:|
| B1 | 1.144 | 18 | 6,06 [4,39, 7,95] | 6,57 [4,83, 8,50] |
| Z | 3.130 | 23 | 11,72 [6,92, 17,80] | 13,55 [8,22, 19,60] |

5.236 lượt ghép đều khớp phép đếm độc lập và cùng giá trị R của phép chiếu thay đổi logit sau MLP. Các ID cực đại không được lưu nên chưa khẳng định chúng là cùng từ. Cận chọn một trong các phép bỏ nhóm giữ hai tên đầu hoặc giữ nguyên khi biết AP từng truy vấn là +3,08 B1 và +2,64 Z trên toàn tập. Loại hướng xóa nhóm cho B1. Z chưa có bộ chọn hợp lệ.

## Hạng của từ khi chưa lưu toàn bộ logit

[Đăng ký](role_tailrank-plan.md) · [Mã](../../../experiments/ext1_pair_replay/role_tailrank_report.py) · [Số liệu](role_tailrank.txt). Hai lần chia dùng cùng một ma trận L trong [mã GPU](../../../experiments/ext1_pair_replay/role_bwritepredict.py). Cực đại nhỏ hơn trong hai nhóm chứa tên đúng là cận trên của logit tên đó. Mỗi giá trị cực đại khác nhau lớn hơn cận chứng minh có thêm ít nhất một từ xếp trước. Đếm cận dưới này trên 262.144 trường hợp tổng hợp có hòa và kiểm tra hai tên đầu thật. Các số dưới đây đều ghép cùng logit cực đại giữa nhóm chứa tên đúng và nhóm khác ở phân hoạch còn lại.

| Cách xác nhận | B1, số sketch | B1, hiệu [95%] | Z, số sketch | Z, hiệu [95%] |
|---|---:|---:|---:|---:|
| Ngoài top 10 | 558 | 3,26 [2,29, 4,59] | 2.001 | 10,70 [6,49, 16,36] |
| Ngoài top 10 theo riêng phân hoạch đối chứng | 356 | 2,83 [1,95, 4,01] | 1.355 | 10,05 [6,13, 15,56] |
| Ngoài top 16 | 222 | 1,87 [1,29, 2,73] | 855 | 10,06 [6,18, 15,09] |

Trong 3.127 và 6.649 sketch đủ điều kiện bỏ nhóm, lần lượt 974 và 3.239 trường hợp chắc chắn có tên đúng ngoài top 10. Số ghép được nhỏ hơn vì còn phải khớp cực đại. Từ có logit thấp vẫn có thể đi kèm bằng chứng xếp hạng. Chưa suy ra mức đóng góp của riêng một từ. Mỗi nhóm B1 có 37–38 từ, nhóm Z có 2.054–2.055 từ. Các nhóm và tập đủ điều kiện khác nhau giữa hai hệ. Chưa có kết luận về hiệu quả trên dữ liệu độc lập.

## Hai nhóm có cùng số từ trong mỗi hệ

[Đăng ký bổ sung](role_tailsize-plan.md) · [Mã](../../../experiments/ext1_pair_replay/role_tailsize_report.py) · [Bảng](role_tailsize.txt). Đối chứng sau khi xem kết quả ghép logit. Giữ cùng sketch, số từ, logit cực đại và biến thiên R ở cực đại. Chỉ xét khi tên lớp chắc chắn ngoài top 10. Hiệu là AP khi bỏ nhóm đối chứng trừ AP khi bỏ nhóm có tên lớp. Đơn vị là điểm AP, CI 95% theo lớp.

| Hệ | Sketch | Lớp | Hiệu [95%] | Hiệu sau trừ đối chứng tên sai [95%] |
|---|---:|---:|---:|---:|
| B1 | 317 | 18 | 2,81 [1,62, 4,46] | 3,04 [1,75, 4,77] trên 300 sketch |
| Z | 1.309 | 23 | 10,25 [5,99, 16,49] | 10,28 [5,98, 16,69] trên 1.251 sketch |

Chuẩn hóa lại photo sau khi bỏ nhóm làm hiệu của Z còn 7,95 [4,57, 12,80]. Chênh một từ về kích thước hai nhóm trong cùng hệ không giải thích hết quan sát. Chỉ 62 sketch trên 14 lớp đủ điều kiện ở cả hai hệ. Các nhóm giữa hai hệ khác nhau lớn về số từ. Không kết luận hệ nào giữ bằng chứng tốt hơn từ hai mức giảm này. Cần [tách từng từ](role_tailword-plan.md) trước khi gán tác dụng riêng cho một tên.
