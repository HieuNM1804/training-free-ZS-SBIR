# Hạng tên đúng chưa thay được AUC photo

**Hậu kiểm có nhãn** trên 13.105 / 11.064 sketch ánh xạ được tên. Chọn trên A rồi chấm B và đảo vai.

|mAP cùng nửa|Ext-1|Ext-2|
|---|---:|---:|
|FP|67,62|64,06|
|P376|75,31|74,96|
|AUC photo|81,74|80,69|
|Hạng tên|75,05|72,74|
|Phá hòa bằng biên|76,47|74,04|
|Tên trừ tâm|76,25|73,69|
|Tên thô|72,06|67,90|
|Tráo tên|19,46|28,35|

**Dừng.** So AUC photo −6,69 [−8,42, −5,12] và −7,94 [−10,59, −5,63]. Hòa ở lựa chọn đầu trên 51,72% / 46,01% sketch. Phá hòa vẫn cách 5,28 / 6,65 điểm.

[Khóa](PATCH_WORD_AUC_PROTOCOL.md) · [A100 0d7f1fcd](patchstudy/patch_word_auc.py) · [Ext-1](patchstudy/patch_word_auc_1.json) · [Ext-2](patchstudy/patch_word_auc_2.json)
