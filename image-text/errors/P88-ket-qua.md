# P88 · Ghép cùng hướng thua đối chứng độc lập

[Đăng ký](P88-status.md) · [Kết quả](p88-stats/extract.json). 14.179 sketch, kiểm tra SHA-256 paired và audit tại notebook. Chỉ chẩn đoán do hòa điểm KD khi đảo gallery. Mốc CLIP 30.160710, Z 75.101004.

|So sánh|mAP|Δ|CI95|Lớp tăng|Sửa|Hỏng|Vào 200|Ra 200|
|---|---:|---:|---|---:|---:|---:|---:|---:|
|Z minus CLIP|75.10100|+44.94029|39.3920, 50.6010|25|28132834399|2948991111|1780106|702956|
|Csync minus CLIP|29.91399|-0.24672|-0.5845, 0.0891|12|5479048365|5271838199|246820|272486|
|Ccross minus CLIP|29.91519|-0.24552|-0.5842, 0.0901|12|5479270584|5272260261|246925|272585|
|Cind minus CLIP|29.92083|-0.23988|-0.5782, 0.0958|12|5473928603|5262354992|246412|272057|
|Csync minus Ccross|29.91399|-0.00120|-0.0026, 0.0003|8|530871283|530671440|31929|31935|
|Csync minus Cind|29.91399|-0.00684|-0.0084, -0.0052|1|263193921|267557366|16441|16462|
|Zsync minus Z|76.65530|+1.55430|1.2672, 1.8715|25|2471545799|1665253102|503623|458301|
|Zcross minus Z|76.65366|+1.55266|1.2651, 1.8705|25|2471753759|1664797096|503590|458443|
|Zind minus Z|76.72627|+1.62526|1.3299, 1.9585|25|2474469122|1641192415|495086|449580|
|Zquery minus Z|76.36512|+1.26411|1.0346, 1.5170|24|2008464468|1331157446|217984|175368|
|Zphoto minus Z|75.45604|+0.35504|0.1879, 0.5255|20|1154557315|1001577565|387551|384074|
|Zsync minus Zcross|76.65530|+0.00165|-0.0028, 0.0060|14|364987255|365651221|151312|151137|
|Zsync minus Zind|76.65530|-0.07096|-0.0907, -0.0539|0|170474201|197458211|76582|76766|
|Zsync minus Zquery|76.65530|+0.29019|0.1296, 0.4508|19|1101161837|972176162|404486|401780|
|Zsync minus Zphoto|76.65530|+1.19926|0.9731, 1.4432|24|1996718298|1343405351|249431|207586|

So với I, S thua cả 25 lớp Z. CLIP trực tiếp giảm điểm so với gốc. Không dùng phép ghép dịch làm phương pháp. Các cặp tính theo thứ hạng KD, gồm cả hòa. Phân tích biên nghiêm ngặt là phép đo riêng.

Kiểm chứng [phép đo khóa](p88-stats/locked-verified.json) trên dữ liệu đầy đủ, 10.000 bootstrap theo lớp: phần tăng tỉ lệ cùng sửa so với đối chứng −0,0242 điểm phần trăm [−0,1616; 0,0921]; phần tăng trên lỗi chung −0,0126 [−0,0601; 0,0211]; phần hỏng thêm +0,0069 [−0,0081; 0,0198]. Khoảng tin cậy chênh biên ghép đồng bộ so với ghép chéo đều chứa 0 cho cả CLIP và Z. Bác bỏ cơ chế mặc dù Z tăng hơn 1,5 điểm.
