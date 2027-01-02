# Thông tin nào giúp chọn patch?

**Hậu kiểm có nhãn.** Chọn giữa FP và 49 patch trên nửa A, chấm B rồi đảo chiều. Điểm mAP.

|Tiêu chí|Ext-1|Ext-2|
|---|---:|---:|
|FP|69,21|63,31|
|P376|76,47|74,68|
|Tên đúng, thiếu thì FP|77,18|71,71|
|Một photo đúng|75,52|72,35|
|Gần ảnh đúng trung bình|78,09|74,06|
|Xa ảnh sai trung bình|6,76|8,82|
|Chênh hai trung bình|80,75|78,08|
|AUC đúng với mọi ảnh sai|82,59|81,20|
|AP|83,23|81,95|

AUC kém AP 0,64 / 0,75. Ưu tiên kiểm tra khả năng ước lượng AUC bằng thông tin trong một sketch. Ext-2 lệch một lựa chọn gần hòa. [Chạy lại](patchstudy/patch_objective_replay.py) đúng thứ tự cộng đã khớp [mốc](SHARED_RIVAL_LIMIT_RESULTS.md).

[Khóa](PATCH_OBJECTIVE_PROTOCOL.md) · [Mã](patchstudy/patch_objective.py) · [Ext-1](patchstudy/patch_objective_1.json) · [Ext-2](patchstudy/patch_objective_replay_2.json)
