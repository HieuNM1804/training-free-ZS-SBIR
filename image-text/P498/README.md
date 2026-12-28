# P498 · Khi bỏ MLP thay đổi cả độ lệch do LayerNorm

Khi nhân với σ, đầu ra sau LayerNorm và phép chiếu trước khi chuẩn hóa L2 có dạng H + M + σb. H gồm đường dư CLS và attention, M là cập nhật MLP chiếu tuyến tính, b là bias LayerNorm đã chiếu. P495 bỏ M và giữ σ. Bỏ MLP ngay trong mạng (P497) còn làm thay đổi σ. P498 khôi phục tỷ số độ lệch chuẩn mới trên cũ từ hướng sau khi bỏ MLP bằng phép chiếu vuông góc. Hậu kiểm 1.000 / 840 sketch, gallery DD đầy đủ. CI 95% theo cụm lớp, 10.000 lần seed 42.

|Biến đổi|Δ Ext-1|Δ Ext-2|
|---|---:|---:|
|write|-0.0653 [-1.5011, +1.2352]|-0.6493 [-3.1834, +1.5971]|
|offset|-0.1551 [-0.2882, -0.0312]|-0.2713 [-0.5197, -0.0301]|
|offset-no-mlp|-0.1337 [-0.2339, -0.0242]|-0.0895 [-0.2950, +0.1167]|
|interaction|+0.0214 [-0.0494, +0.1041]|+0.1817 [+0.0006, +0.3753]|
|actual|-0.1990 [-1.6441, +1.0812]|-0.7388 [-3.3687, +1.5827]|

`write` là bỏ M giữ σ, `offset` là chỉ đổi σ, `offset-no-mlp` là đổi σ sau khi bỏ M. `actual` là bỏ M và tính lại σ. Xem checks.json và scores.csv. Tái lập bằng run.py launch, run.py check, report.py sau các bước P484 và P497.