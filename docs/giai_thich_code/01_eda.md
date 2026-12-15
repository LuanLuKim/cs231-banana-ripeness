# Đọc mã EDA cho bài toán nhận biết độ chín của chuối

[Mục lục toàn bộ tài liệu](README.md)

> [Notebook EDA](../../notebooks/eda.ipynb) có 31 ô, gồm 17 ô Python từ `In [1]` đến `In [17]`. Báo cáo ô 20 ghi 15:03 ngày 13/12/2026, còn [bản xuất TXT](../../notebooks/eda_output/so_sanh_dataset.txt) ghi 15:25 cùng ngày. Hai bản đều dùng `MODE = 'all'`. Bảng dưới dùng [các CSV đã xuất](../../notebooks/eda_output/README.md). Thời gian tính hash có thể khác giữa các lần chạy.

## Từ ảnh thô đến số đưa vào báo cáo

EDA đọc được **6.275 ảnh**. Trong đó **6.274 ảnh đủ đặc trưng cho ANOVA** vì một ảnh BananaImageBD thiếu `hue_mean`. Tiền xử lý cũng đọc 6.274 ảnh, nhưng lần đó số ảnh GitHub ít hơn một. Hai con số bằng nhau vì hai lý do khác nhau.

| Nguồn và bảng điểm F | Phân bố nhãn gốc | Kích thước phổ biến | Ảnh dùng cho ANOVA / hợp lệ | Đặc trưng dẫn đầu | F |
|---|---|---:|---:|---|---:|
| [BananaID](../../notebooks/eda_output/BananaID/feature_separability.csv) | Unripe 408, Half_Ripe 488, Ripe 616, Overripe 448 | 384×256 | 1.960 / 1.960 | `hue_mean` | 1.503,24 |
| [BananaImageBD](../../notebooks/eda_output/BananaImageBD/feature_separability.csv) | Green 212, Semi-ripe 204, Ripe 201, Overripe 203 | 256×256 | 819 / 820 | `green_frac` | 587,58 |
| [BananaRipeness_GitHub](../../notebooks/eda_output/BananaRipeness_GitHub/feature_separability.csv) | Class A 1.429, Class B 815, Class C 559, Class D 692 | 224×224 | 3.495 / 3.495 | `green_frac` | 2.032,75 |

**Từ pixel đến tỷ lệ xanh.** Ô 9 thu ảnh về 128×128. `green_frac` đếm pixel có 70° ≤ H < 170°, S > 0,25 và V > 0,2 rồi chia cho toàn bộ 16.384 pixel, kể cả nền. Trung bình trên 212 ảnh Green của BananaImageBD là **9,4%**. Tỷ lệ này có thể chịu ảnh hưởng của nền và diện tích quả trong khung hình.

**Từ tỷ lệ xanh đến điểm F.** Ô 11 dùng `f_classif` để tính ANOVA một yếu tố cho từng đặc trưng. Với N ảnh và k lớp, lấy tổng bình phương chênh lệch giữa trung bình lớp và trung bình chung, có trọng số theo số ảnh mỗi lớp, chia cho k − 1. Chia kết quả này cho tổng bình phương chênh lệch giữa từng ảnh và trung bình lớp của nó đã chia cho N − k. Giá trị F cao cho thấy khác biệt trung bình giữa các lớp lớn so với dao động nội lớp. Dùng F để xếp hạng đặc trưng **trong từng nguồn** vì cỡ mẫu và điều kiện chụp khác nhau. F không đo độ chính xác trên ảnh mới.

**Vì sao BananaImageBD dùng 819 ảnh?** Trong [bảng đặc trưng](../../notebooks/eda_output/BananaImageBD/valid_with_features.csv), `Overripe_5.jpg` không có pixel đạt điều kiện tính `hue_mean`, nên ô 9 trả `NaN`. Ô 11 bỏ dòng này khi lập ma trận ANOVA cho tất cả đặc trưng. Ảnh vẫn có trong thống kê lớp, các phép tính pixel có giá trị và thí nghiệm hash. Số MD5 phân biệt của nguồn này cũng là 819, do một cặp trùng byte được đếm riêng.

<a id="fisher-hsv"></a>

### Điểm F có đủ để chọn HSV?

**Có cơ sở để thử HSV cho phân loại độ chín.** Ở cả ba nguồn, `hue_mean` và `green_frac` đều xếp trên từng kênh R, G, B trung bình. Hai đặc trưng này đo sắc độ của pixel đủ màu và tỷ lệ pixel xanh trong ảnh. Chúng gợi ý rằng thay đổi màu theo độ chín đáng để mô hình khai thác.

| Nguồn | F của `hue_mean` | F của `green_frac` | F cao nhất trong ba kênh RGB trung bình | Fisher B/W của đặc trưng dẫn đầu |
|---|---:|---:|---:|---:|
| BananaID | **1.503,24** | 358,01 | B · 150,57 | 2,3056 |
| BananaImageBD | 283,92 | **587,58** | R · 150,86 | 2,1629 |
| BananaRipeness_GitHub | 901,70 | **2.032,75** | R · 233,80 | 1,7468 |

**Cách gọi điểm.** Cột `score` trong ba CSV ở trên do `f_classif` tính và là **F của ANOVA**. Trong phần đối chiếu này, Fisher score một biến được định nghĩa là `B/W`, với B là tổng bình phương giữa lớp có trọng số theo số ảnh, W là tổng bình phương trong lớp. Khi dùng cùng N ảnh và k lớp, `F = (B/W) × (N − k)/(k − 1)`. Vì vậy thứ hạng đặc trưng trong mỗi nguồn giữ nguyên, còn giá trị hai thước đo khác nhau. Cột cuối được tính bổ sung từ dữ liệu từng ảnh.

**Điểm cao trên bốn lớp có thể che khuất cặp khó.** Tính lại B/W trên từng cặp nhãn liền kề của [BananaImageBD](../../notebooks/eda_output/BananaImageBD/valid_with_features.csv) cho kết quả sau. Các đặc trưng dùng cùng tập 819 ảnh đủ dữ liệu trước khi chọn cặp.

| Hai nhãn | `green_frac` | `hue_mean` | `yellow_frac` | `brown_frac` | R trung bình | `dark_frac` |
|---|---:|---:|---:|---:|---:|---:|
| Green và Semi-ripe | **1,3037** | 0,5139 | 0,6525 | 0,1824 | 0,0681 | 0,3062 |
| Semi-ripe và Ripe | 0,3079 | **1,1586** | 0,8985 | 0,0543 | 0,5203 | 0,0822 |
| Ripe và Overripe | 0,0320 | 0,0116 | 0,6429 | 0,2576 | 0,4797 | **1,9737** |

Ở hai lớp cuối, sắc độ trung bình trong mask của [tiền xử lý, ô 38](../../notebooks/preprocessing.ipynb) cũng chỉ cách nhau 1,8° (44,1° và 42,3°). Tỷ lệ pixel tối (`dark_frac`) đứng đầu cả 12 đặc trưng ở cặp này. Ô 9 định nghĩa pixel tối bằng trung bình R, G, B dưới 0,2 trên thang 0–1, còn V của HSV lấy giá trị lớn nhất trong ba kênh. Kết quả gợi ý nên giữ cả thông tin màu và độ sáng khi thử histogram H–S–V. Riêng điểm `dark_frac` chưa chứng minh V là cách biểu diễn độ sáng tốt nhất.

**Giới hạn khi báo cáo**

- EDA đo các đặc trưng vô hướng trên ảnh thô, trước lọc trùng và chia tập. `green_frac`, `yellow_frac` và `brown_frac` dùng các khoảng màu thiết kế sẵn. [SVM màu](../../notebooks/svm_color/svm_color.ipynb) học trên histogram 3D gồm 1.728 ô. Điểm F chưa xác định HSV tốt hơn RGB, 12 khoảng mỗi kênh là tối ưu hay mô hình sẽ tổng quát sang nguồn mới.
- Muốn so không gian màu, dùng cùng ảnh, mask, số ô, cách chuẩn hóa, fold theo nhóm và lưới C cho histogram RGB và HSV. So macro-F1 trên validation với cùng quy trình chọn C trong train. Nếu mục tiêu là chuyển miền, giữ BananaImageBD ngoài bước chọn mô hình.
- Xếp hạng theo **nhãn độ chín của ảnh** không đánh giá việc phân biệt **pixel quả và nền**. Cột `saturation` của EDA là trung bình `max(R,G,B) − min(R,G,B)` trên RGB chuẩn hóa. Kênh S của HSV mà Otsu dùng còn chia chênh lệch đó cho giá trị kênh lớn nhất khi giá trị này dương. [Đối chiếu tham số tiền xử lý](02_preprocessing.md#bang-chung-eda).

<details>
<summary>Tính lại Fisher score từ các CSV bằng Python, chạy từ thư mục gốc của kho</summary>

```python
from pathlib import Path
from csv import DictReader
from statistics import mean

def fisher(rows, labels, feature):
    groups = [[float(r[feature]) for r in rows if r["label"] == y] for y in labels]
    overall = mean(x for g in groups for x in g)
    centers = [mean(g) for g in groups]
    between = sum(len(g) * (m - overall)**2 for g, m in zip(groups, centers))
    within = sum((x - m)**2 for g, m in zip(groups, centers) for x in g)
    return between / within

orders = {
    "BananaID": ["Unripe", "Half_Ripe", "Ripe", "Overripe"],
    "BananaImageBD": ["Green", "Semi-ripe", "Ripe", "Overripe"],
    "BananaRipeness_GitHub": ["Class A", "Class B", "Class C", "Class D"],
}
for name, order in orders.items():
    folder = Path("notebooks/eda_output") / name
    with (folder / "feature_separability.csv").open(encoding="utf-8-sig") as f:
        features = [r["feature"] for r in DictReader(f)]
    with (folder / "valid_with_features.csv").open(encoding="utf-8-sig") as f:
        rows = [r for r in DictReader(f) if all(r[k] for k in features)]
    for labels in [order] + [order[i:i+2] for i in range(3)]:
        scores = {k: round(fisher(rows, labels, k), 4) for k in features}
        print(name, labels, scores)
```

</details>

### Nguồn dữ liệu

Mendeley BananaID V1 liệt kê riêng 1.960 ảnh độ chín gốc và 7.000 ảnh độ chín đã tăng cường. Mendeley BananaImageBD V2 liệt kê 820 ảnh độ chín gốc, tách khỏi 2.471 ảnh của bài toán nhận giống. Hai bộ đếm từng lớp ở bảng trên khớp công bố. Với nguồn GitHub, 3.495 là số file đúng hậu tố EDA tải/quét được sau lọc trong lần đã lưu, gồm riêng nội dung dưới nhánh ảnh thật và loại đường dẫn varying illumination. Mã truy cập Contents API mà không cố định commit nên cần kèm mốc lần chạy khi trích số. [BananaID V1](https://data.mendeley.com/datasets/h6n5srjjyw/1) · [BananaImageBD V2](https://data.mendeley.com/datasets/ptfscwtnyz/2) · [Kho ảnh BananaRipeness của tác giả](https://github.com/luischuquim/BananaRipeness)

### Một nhóm hash biểu thị điều gì?

| Đầu ra đã lưu ở ô 12 | BananaID | BananaImageBD | GitHub |
|---|---:|---:|---:|
| MD5 phân biệt / file được đọc | 1.960 / 1.960 | 819 / 820 | 3.483 / 3.495 |
| Nhóm MD5 lặp (file trong các nhóm) | 0 (0) | 1 (2) | 12 (24) |
| Nhóm MD5 xuất hiện ở nhiều split gốc | 0 | 0 | 5 |
| Nhóm MD5 bị gán nhiều nhãn | 0 | 1 | 1 |
| Cặp dHash 64 bit/Pillow cách nhau ≤6 bit | 3.315 | 1.685 | 770 |
| Thành phần liên thông tạo bởi các cặp trên | 888 | 481 | 2.920 |

MD5 xét byte file. dHash xét thứ tự sáng tối trên một lưới đã thu nhỏ. Mỗi ảnh là một đỉnh, mỗi cặp đạt ngưỡng là một cạnh. Số thành phần liên thông trả lời “còn mấy nhóm nếu nối theo quy tắc này?”. Chẳng hạn BananaID có 1.960 MD5 khác nhau và 888 thành phần dHash. Không thể từ đó kết luận có 1.072 ảnh sao chép hoặc 888 quả chuối. Cùng quả chụp nhiều góc, hai quả khác nhau trên nền studio và các chuỗi ảnh nối bắc cầu đều có thể xuất hiện. Con số 5 nhóm MD5 ở GitHub là dấu hiệu cụ thể hơn về rò rỉ ở split gốc. Các nhãn nguồn khác tên cũng chưa được đồng nhất trong phần EDA.

Ô 14 cho **91 cặp** giữa BananaID và BananaImageBD (64/1.960 ảnh phía ID, 4/820 ảnh phía BD), **0 cặp** giữa BananaID và GitHub, **18 cặp** giữa BananaImageBD và GitHub. Mọi giao MD5 và dHash khít trong ba cặp nguồn đều bằng 0. Chẳng hạn bốn ảnh BD có thể góp vào 91 cặp, nên “số cặp” không thể thay cho “số ảnh”. Đây là kết quả dHash64/Pillow của ô 9. Ô 25 dùng OpenCV với cách chuyển xám, giải mã và nội suy riêng. Hai lần cùng ghi “dHash 64 bit” nhưng không có bảo đảm ra cùng từng bit hoặc cùng số cặp.

<a id="chon-hash"></a>

### Vì sao nhóm chọn pHash-256?

Khi lọc dữ liệu, một cặp báo nhầm có thể khiến nhóm bỏ mất một ảnh hữu ích. Nhóm ưu tiên **giảm số lượt báo nhầm khi yêu cầu phát hiện ít nhất 95% bản sao mô phỏng**. Với tiêu chí đó, pHash-256 xếp đầu trong sáu cấu hình. Cần tách quyết định chọn hàm hash khỏi quyết định đặt ngưỡng lọc và gom nhóm.

Ô 23 chọn 400 ảnh, tạo 7 bản biến đổi cho mỗi ảnh và thu được 2.800 cặp dương. 20.000 lượt âm giả định lấy trong cùng nguồn, cùng nhãn, khác MD5 và loại các cặp cùng ID quả nếu biết. Ô 24 lấy phân vị 95% của khoảng cách dương riêng cho từng hash. Sau đó đếm số lượt âm có khoảng cách nhỏ hơn hoặc bằng ngưỡng đó. Chia số lượt này cho 20.000 được FPR.

| Hash | Ngưỡng @95% (bit) | Lượt báo nhầm | FPR @95% | AUC |
|---|---:|---:|---:|---:|
| pHash-256 | 78 | **48** | **0,240%** | 0,9991 |
| pHash-64 | 10 | 60 | 0,300% | **0,9995** |
| dHash-64 | 9 | 299 | 1,495% | 0,9976 |
| dHash-256 | 54 | 957 | 4,785% | 0,9938 |
| aHash-64 | 6 | 1.064 | 5,320% | 0,9936 |
| aHash-256 | 26 | 1.153 | 5,765% | 0,9925 |

[Bảng gốc của sáu hash](../../notebooks/eda_output/hash_compare/hash_summary.csv) cho thấy pHash-256 báo nhầm ít hơn pHash-64 **12 lượt** (0,060 điểm phần trăm). AUC đo khả năng xếp hạng cặp trên toàn dải ngưỡng nên pHash-64 có thể đứng đầu theo AUC. Chênh lệch nhỏ giữa hai pHash chưa được kiểm định trên mẫu độc lập. Thí nghiệm cũng chưa so trực tiếp hai độ dài tại cùng FPR thấp như lúc lọc thật.

**Vì sao không lọc ở 78 bit?** Mốc này giúp pHash-256 đạt recall 95,25%, gồm 267/400 bản cắt viền và toàn bộ 2.400 bản còn lại. Nhưng trên ảnh thật khác MD5, nó nối 11.478 cặp, trong đó 6.428 cặp BananaID có ID khác nhau. Vì vậy nhóm dùng ngưỡng thấp hơn cho hai bước trong tiền xử lý. [Xem ngưỡng trên bản sao](../../notebooks/eda_output/hash_compare/phash256_operating_thresholds.csv) và [trên ảnh thật](../../notebooks/eda_output/hash_compare/phash256_real_sweep.csv).

| Quy tắc dHash, đầu ra thực có ở ô 24–25 | Recall cặp dương | FPR 20.000 lượt âm | Cặp trên 6.275 ảnh | Cạnh cùng nguồn có nhãn khác | Cạnh có ID quả cả hai đầu và khác quả |
|---|---:|---:|---:|---:|---:|
| dHash-64 ≤6 | 89,0% | 0,365% | 15.251 | 54,9% | 97,4% |
| dHash-256 ≤6 | 51,6% | 0,000% | 42 | 9,5% | 0,0% |
| dHash-256 ≤16 | 76,0% | 0,005% | 255 | 9,0% | 66,7% |

Trong 15.251 cặp mà dHash-64 chấp nhận, **15.001** cặp có khoảng cách dHash-256 >16. Ngưỡng 6 bit trên hai độ dài lần lượt tương ứng 9,375% và 2,34375% vị trí. Ở mẫu âm đã rút, dHash-256 ≤6 thu được 0 lỗi quan sát, ≤16 thu được 1 lỗi. FPR thực tế cho ảnh mới vẫn có độ bất định. Khóa “quả” chỉ có ở BananaID và phụ thuộc khả năng phân tích tên file. Mẫu âm có thể chứa lại cùng cặp qua các lượt, cặp khác MD5 vẫn có thể là bản sao nén lại. Notebook cũng không khảo sát lật, xoay hoặc một tập kiểm định độc lập để đánh giá các ngưỡng đã chọn. Nhãn khác là dấu hiệu cần soát vì chính một file cũng có thể mang nhãn mâu thuẫn.

**Cách đọc nhãn trong CSV.** Ô 22 giữ ba quy tắc dHash cũ trong `RULES` để đối chiếu. Các hàng ghi “preprocessing” trong [hash_rules.csv](../../notebooks/eda_output/hash_compare/hash_rules.csv) mô tả bản cũ. [Tiền xử lý hiện tại](../../notebooks/preprocessing.ipynb) dùng pHash-256 ở 10 và 24 bit. Hai ngưỡng này được khảo sát riêng ở ô 27 và 28.

### Kiểm chứng ngưỡng trên toàn bộ ảnh thật: lý do không dùng 78 bit

Bảng dưới đây lấy từ **output đã lưu của ô có `def real_pairs(k, thr):` (ô 25 trong bản 31 cell)**. Đồ thị lân cận dùng OpenCV pHash/dHash/aHash và khoảng cách Hamming. Khác với bảng sweep preprocessing, bảng này **không loại các cặp trùng MD5 trước khi đếm**. Tỷ lệ khác nhãn chỉ tính trên các cặp cùng nguồn; tỷ lệ khác quả chỉ tính trên các cặp có ID ở cả hai đầu (BananaID). Không gọi các tỷ lệ này là FPR trên toàn bộ tập.

| Quy tắc | Số cặp | Số ảnh tham gia | Cặp khác nguồn | Khác nhãn trong cùng nguồn (%) | BananaID khác ID quả (%) |
|---|---:|---:|---:|---:|---:|
| dHash-64 ≤6 (EDA ban đầu) | 15.251 | 2.805 | 301 | 54,9 | 97,4 |
| dHash-256 ≤6 (preprocessing v1) | 42 | 81 | 0 | 9,5 | 0,0 |
| dHash-256 ≤16 (preprocessing v1) | 255 | 444 | 0 | 9,0 | 66,7 |
| pHash-256 ≤78 (@95%) | 11.491 | 4.092 | 437 | 51,1 | 97,6 |
| pHash-64 ≤10 (@95%) | 17.387 | 3.911 | 772 | 60,2 | 98,3 |
| dHash-64 ≤9 (@95%) | 97.476 | 3.978 | 1.983 | 64,8 | 99,0 |
| dHash-256 ≤54 (@95%) | 370.290 | 4.211 | 8.661 | 69,5 | 99,5 |
| aHash-64 ≤6 (@95%) | 472.164 | 4.661 | 24.992 | 71,8 | 99,6 |
| aHash-256 ≤26 (@95%) | 525.809 | 4.184 | 26.552 | 72,1 | 99,6 |

Trong lần EDA này có 6.275 ảnh, tương ứng 19.684.675 cặp không thứ tự có thể so sánh. 0,240% là FPR đo trên 20.000 lượt âm giả định theo quy tắc lấy mẫu riêng, không thể suy ra trực tiếp số cặp nhầm của toàn bộ dữ liệu. Kết quả 11.491 cặp ở ngưỡng 78, kèm 97,6% khác ID trong các cặp có ID, cho thấy ngưỡng này quá rộng để trực tiếp loại trùng. Không phải 97,6% của toàn bộ 11.491 cặp.

**Đối chiếu lịch sử cấu hình:** EDA ban đầu dùng dHash-64/6; preprocessing v1 dùng dHash-256/6 để loại trùng và /16 để gom nhóm; preprocessing v2 dùng pHash-256/10 và /24. Ba quy tắc dHash xuất hiện trong `RULES` của EDA hiện tại; 10/24 xuất hiện ở cấu hình preprocessing hiện tại và hai cell EDA bổ sung. Đây không phải bằng chứng về thứ tự từng quyết định của nhóm. Số 16 của dHash v1 khác với số 16 trong sweep pHash v2.

### Đối chiếu các ngưỡng vận hành với preprocessing (lần chạy đã lưu)

| pHash-256 (bit) | Cặp khác MD5 | Khác nhãn (%) | Cùng ID quả | Khác ID quả |
|---:|---:|---:|---:|---:|
| 4 | 79 | 10,1 | 1 | 0 |
| 6 | 134 | 7,5 | 1 | 0 |
| 8 | 168 | 8,3 | 1 | 0 |
| **10** | **198** | **8,6** | **1** | **0** |
| 12 | 207 | 9,7 | 1 | 0 |
| 16 | 225 | 9,8 | 1 | 0 |
| 20 | 245 | 9,0 | 1 | 4 |
| **24** | **265** | **9,1** | **1** | **7** |
| 28 | 311 | 9,6 | 1 | 11 |
| 32 | 349 | 9,7 | 5 | 19 |
| 40 | 455 | 13,4 | 7 | 56 |

Nguồn: `preprocessing.ipynb`, output của `preprocess(...)` và `threshold_sweep.csv` được hiển thị lại ở ô 30. Dữ liệu gồm 6.274 ảnh, khác lần EDA mới một ảnh. Tất cả ngưỡng trên có 0 cặp khác nguồn trong lần preprocessing này.

- 10→16 bit thêm 27 cặp, trong đó 5 cặp khác nhãn và 22 cặp cùng nhãn (đối chiếu số đếm ở ô 28 của EDA). Cả hai ngưỡng chỉ có 1 cặp có ID ở cả hai đầu; không đủ căn cứ cho rằng 10 tối ưu hoặc toàn bộ các cặp đều là bản sao.
- 10 bit là lựa chọn thận trọng vì xóa nhầm làm mất dữ liệu; 24 bit nới rộng để giữ ảnh nghi liên quan trong cùng split. 24 bit đã có 7 cặp khác quả, nên không đồng nhất nhóm với một quả thật. Các số đếm trước lọc không phải số cạnh còn lại sau lọc trùng.
- ID quả bổ sung quan hệ mà hash không phát hiện. Các góc chụp của cùng một quả không nhất thiết là bản sao ảnh. Không đánh đồng recall tìm cùng ID quả với recall phát hiện bản sao mô phỏng.
- Ngưỡng 10/24 được khai báo trước khi gọi sweep; bảng này kiểm tra tính hợp lý của các lựa chọn, không tự tối ưu chúng. Nếu kết quả bổ sung không ủng hộ ngưỡng hiện tại, báo đúng kết quả, không diễn giải cưỡng ép.

### Kiểm chứng bổ sung pHash-256 tại ngưỡng vận hành (ô 27)

Ô 27 dùng lại `POS`, `NEG` từ ô 23, không tính lại hash. 2.800 cặp dương gồm 400 cặp crop và 2.400 cặp thuộc sáu biến đổi còn lại; 20.000 lượt âm giả định có cùng nguồn, cùng nhãn, khác MD5 và không cùng ID nếu biết. Recall = số cặp dương có khoảng cách ≤ ngưỡng / số cặp dương; FPR = số lượt âm có khoảng cách ≤ ngưỡng / 20.000. Đây là kiểm chứng **hậu nghiệm** trên cùng mẫu EDA, không phải bộ kiểm định độc lập.

| Ngưỡng (bit) | Recall (%) | Recall không crop (%) | Recall crop (%) | Lượt âm nhận nhầm | FPR (%) |
|---:|---:|---:|---:|---:|---:|
| 4 | 78,857 | 92,000 | 0,00 | 1 | 0,005 |
| 6 | 82,893 | 96,708 | 0,00 | 1 | 0,005 |
| 8 | 84,429 | 98,500 | 0,00 | 2 | 0,010 |
| **10** | **85,107** | **99,292** | **0,00** | **2** | **0,010** |
| 12 | 85,393 | 99,625 | 0,00 | 2 | 0,010 |
| 16 | 85,571 | 99,833 | 0,00 | 2 | 0,010 |
| 20 | 85,714 | 100,000 | 0,00 | 2 | 0,010 |
| **24** | **85,714** | **100,000** | **0,00** | **2** | **0,010** |
| 28 | 85,750 | 100,000 | 0,25 | 5 | 0,025 |
| 32 | 85,821 | 100,000 | 0,75 | 5 | 0,025 |
| 40 | 86,143 | 100,000 | 3,00 | 7 | 0,035 |
| 78 | 95,250 | 100,000 | 66,75 | 48 | 0,240 |

Nguồn: output ô 27, bảng `phash_sweep`, ghi `phash256_operating_thresholds.csv`. Cột không crop loại riêng phép cắt viền khỏi mẫu số; không được báo 99,292% là recall trên cả bảy phép.

**Recall (%) theo từng phép biến đổi** (output `recall_by_transform`, file [`phash256_recall_by_threshold.csv`](../../notebooks/eda_output/hash_compare/phash256_recall_by_threshold.csv)):

| Phép biến đổi | 4 | 6 | 8 | 10 | 12 | 16 | 20 | 24 | 28 | 32 | 40 | 78 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Cắt viền 5% | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0,25 | 0,75 | 3 | 66,75 |
| Mờ Gauss 5×5 | 99,25 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| JPEG q=60 | 90 | 96,25 | 98,25 | 99,50 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| Sáng +30 | 89,50 | 93,50 | 95 | 97,25 | 98,50 | 99,25 | 100 | 100 | 100 | 100 | 100 | 100 |
| Thu nhỏ 50% | 99,75 | 99,75 | 99,75 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| Thu nhỏ + JPEG | 75,50 | 91,25 | 98 | 99 | 99,25 | 99,75 | 100 | 100 | 100 | 100 | 100 | 100 |
| Tương phản ×0,8 | 98 | 99,50 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |

**Diễn giải ngưỡng 10:** 2.383/2.400 cặp không crop (99,292%), 0/400 crop, tổng 2.383/2.800 (85,107%), 2/20.000 lượt âm (0,010%). 8→10 bắt thêm 19 cặp dương, 10→16 chỉ thêm 13 cặp, FPR quan sát vẫn bằng nhau. Vì vậy 10 là mức chặt hợp lý nếu ưu tiên hạn chế xóa nhầm trên ảnh thật; không thể nói FPR tăng khi từ 10 lên 16. Bản sao crop vẫn bị bỏ sót.

**Diễn giải ngưỡng 24:** 2.400/2.400 cặp không crop, 0/400 crop, tổng 85,714%, FPR 0,010%. 10→24 chỉ thêm 17 cặp dương, và 20 đã cho cùng recall/FPR như 24. Từ 28 trở lên mới thấy tăng lượt âm nhận nhầm. 24 là ngưỡng gom nhóm rộng hơn, không xóa ảnh; dữ liệu chưa chứng minh nó tốt hơn 20. 78 bắt thêm 267 cặp crop so với 24 nhưng tăng lượt âm từ 2 lên 48; trên dữ liệu thật cũng nối quá nhiều ảnh khác quả. Không lấy FPR mô phỏng làm tỷ lệ xóa nhầm thực tế.

### Quét trên ảnh thật và kiểm tra Fruit ID (ô 28)

`real_pairs("pHash-256", 78)` tìm cặp một lần, sau đó loại cặp trùng MD5 và tính số bit khác để lọc theo từng ngưỡng. Cột khác nhãn chỉ đếm cặp cùng nguồn; cột cùng/khác quả chỉ đếm cặp có ID cả hai đầu. Mẫu số của `same_fruit_recall` là **2.940 cặp cùng ID khác MD5**, tương ứng 490 nhóm bốn góc × 6 cặp trong BananaID, không phải số quả hay số ảnh.

| Ngưỡng (bit) | Cặp khác MD5 | Khác nguồn | Khác nhãn cùng nguồn | Cùng ID quả | Khác ID quả | Recall cùng quả (%) |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 79 | 0 | 8 | 1 | 0 | 0,034 |
| 6 | 134 | 0 | 10 | 1 | 0 | 0,034 |
| 8 | 168 | 0 | 14 | 1 | 0 | 0,034 |
| **10** | **198** | **0** | **17** | **1** | **0** | **0,034** |
| 12 | 207 | 0 | 20 | 1 | 0 | 0,034 |
| 16 | 225 | 0 | 22 | 1 | 0 | 0,034 |
| 20 | 245 | 0 | 22 | 1 | 4 | 0,034 |
| **24** | **265** | **0** | **24** | **1** | **7** | **0,034** |
| 28 | 311 | 0 | 30 | 1 | 11 | 0,034 |
| 32 | 349 | 0 | 34 | 5 | 19 | 0,170 |
| 40 | 455 | 0 | 61 | 7 | 56 | 0,238 |
| 78 | 11.478 | 437 | 5.652 | 156 | 6.428 | 5,306 |

Nguồn: output ô 28, `phash256_real_sweep.csv`. Ô 25 có 11.491 cặp ở 78 vì chưa loại 13 cặp MD5 trùng; ô 28 còn 11.478. Số cặp ở 4–40 trùng với sweep preprocessing đã lưu dù EDA nhiều hơn một ảnh; không suy ra từ đó mọi file hai lần chạy giống nhau.

**Lý do cần Fruit ID:** 24 chỉ phát hiện trực tiếp 1/2.940 cặp cùng quả (0,034%); ngay cả 78 chỉ 156/2.940 (5,306%). pHash giỏi nhận bản sao gần về bố cục, không phải bộ nhận dạng từng quả qua nhiều góc. Recall cặp trực tiếp không phải tỷ lệ quả được gom đúng sau liên thông. Việc nối cùng ID là cần thiết để bảo đảm bốn góc của quả BananaID không bị chia tách. Hai nguồn khác không có ID nên chỉ kiểm soát các quan hệ phát hiện được. Số cặp khác ID (ví dụ 7 ở 24) không phải FPR toàn bộ ảnh; 0 ở 10 không có nghĩa không xóa nhầm.

**Kết luận về ngưỡng.** Nhóm dùng 10 bit và cùng nhãn để lọc thận trọng, 24 bit để ràng buộc các ảnh nghi liên quan vào cùng tập. So với 20 bit, 24 bit cho cùng recall mô phỏng và recall cặp cùng ID, nhưng nối thêm 20 cặp ảnh thật, trong đó thêm 3 cặp khác ID. Dữ liệu chưa chứng minh 24 bit là ngưỡng tối ưu. FPR 0,010% trên mẫu đối chứng không cho biết tỷ lệ ảnh thật bị xóa nhầm.

### Lưu ý cấu hình dữ liệu khi chạy lại EDA

- `dir` chỉ định thư mục gốc. Nếu không rỗng, `resolve()` trả về ngay, bỏ qua `match` và `allow_aug`. `list_images()` duyệt đệ quy, chỉ kiểm tra `EXT` và `exclude`. Ngay cả tự dò, `allow_aug=False` chỉ lọc ứng viên thư mục chứ không lọc toàn bộ cây con khi scan.
- Nếu dùng dữ liệu GitHub đã có trong Kaggle Input, đặt `dir` đúng thư mục ảnh thật (`Real Dataset` hoặc thư mục chỉ chứa ảnh thật). Điều kiện `if not d['github'] or d['dir']: continue` bỏ bước tải. Nếu để rỗng, notebook vẫn vào quy trình tải dù dữ liệu có trong Input; cache ở Working có thể giúp bỏ tải lại file đã có đúng kích thước.
- `paths` chỉ giới hạn nhánh khi tải từ GitHub, không giới hạn scan khi `dir` được cung cấp. `exclude=['augmented', 'synthetic', 'varying illumination']` là ví dụ bộ lọc từ khóa nếu phù hợp cấu trúc thật; không thay thế việc chỉ đúng thư mục gốc. Kiểm tra số ảnh từng nguồn sau khi thay đường dẫn, không giả định dữ liệu hoàn toàn giống lần trước.

## Đọc theo ô và dòng

Số ô bắt đầu từ **1**, tính cả Markdown, và số dòng bắt đầu lại từ **1** trong từng ô. Giá trị `In[...]` của Jupyter phản ánh lần thực thi trong kernel. Phần dưới theo vị trí thật trong tệp, gồm đủ 17 ô Python, 1.334 dòng vật lý. Cột bên trái ghi số dòng gốc. Mỗi ô có phần mở rộng để xem nguyên mã với số dòng, kể cả dòng trắng và chú thích. Các khoảng ghi hàng đơn như “9–11” đi theo thứ tự các vế trong mã.

| Vị trí | Có gì trong ô Markdown đứng trước hoặc giữa các ô mã |
|---|---|
| 1–2 → 3 | Bản đồ đầu ra, chế độ chạy và cấu hình nguồn |
| 4 → 5, 6 → 7 | Tải nhánh GitHub cần thiết rồi định vị từng bộ ảnh |
| 8 → 9, 10 → 11–12 | Công cụ tính đặc trưng, lập bảng và chạy EDA lần lượt |
| 13 → 14, 15 → 16 | So chéo giữa nguồn và so sánh bằng biểu đồ |
| 17 → 18, 19 → 20 | Báo cáo từng nguồn và bảng tổng hợp |
| 21 → 22–25 | Thí nghiệm sáu hash, lấy mẫu, đánh giá và kiểm tra trên ảnh thật |
| 26 → 27–28 | Hai khảo sát bổ sung pHash-256: recall/FPR và ảnh thật/Fruit ID |
| 29–30 → 31 | Lý do chọn pHash-256, ngưỡng lọc và gom nhóm và kiểm kê file đầu ra |

Các thư viện định nghĩa cách tính hoặc ý nghĩa của một tham số, còn các mốc 128 px, 512 hàng/khối, 400 ảnh gốc, ngưỡng màu và các mức phân loại trong phần báo cáo là những lựa chọn trong notebook. Khi mã không ghi thử nghiệm tối ưu hóa, các diễn giải dưới đây mô tả tác dụng quan sát được của lựa chọn đó. Kiểm tra ảnh bằng verify và mở lại file là hành vi theo Pillow; chi tiết phân vị, AUC và Hamming chuẩn hóa có thể tra trong tài liệu tương ứng. [Pillow Image.verify](https://pillow.readthedocs.io/en/stable/reference/Image.html#PIL.Image.Image.verify) · [NumPy quantile](https://numpy.org/doc/stable/reference/generated/numpy.quantile.html) · [scikit-learn ROC AUC](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.roc_auc_score.html) · [SciPy Hamming](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.hamming.html)

DCT là phép biến đổi đứng sau biến thể pHash ở ô 22. Để hiểu vì sao cần thử độ bền với nhiều phép sửa ảnh, có thể xem nghiên cứu so sánh nhiều phương pháp hash cảm nhận của Zauner. Thực nghiệm trong notebook có tập ảnh, phép biến đổi và định nghĩa hash riêng, nên mọi ngưỡng và tỷ lệ trong tài liệu này đều phải truy về ô đã tính. [OpenCV DCT](https://docs.opencv.org/4.x/d2/de8/group__core__array.html) · [Christoph Zauner, Implementation and Benchmarking of Perceptual Image Hash Functions (2010)](https://zauner.nllk.net/research/)

[Ô 3](#o-3) · [Ô 5](#o-5) · [Ô 7](#o-7) · [Ô 9](#o-9) · [Ô 11](#o-11) · [Ô 12](#o-12) · [Ô 14](#o-14) · [Ô 16](#o-16) · [Ô 18](#o-18) · [Ô 20](#o-20) · [Ô 22](#o-22) · [Ô 23](#o-23) · [Ô 24](#o-24) · [Ô 25](#o-25) · [Ô 27](#o-27) · [Ô 28](#o-28) · [Ô 31](#o-31)

<a id="o-3"></a>

### Ô 3 · Chọn nguồn ảnh và cấu hình chung

| Dòng | Giải thích |
|---:|---|
| 1 | Path biểu diễn đường dẫn, nối các thành phần bằng toán tử / và duyệt thư mục. |
| 2 | hashlib tính MD5, json đọc/ghi danh sách GitHub, os tìm đường dẫn cha chung, re xử lý tên, warnings điều khiển cảnh báo. shutil được nhập nhưng không được gọi. |
| 3 | datetime lấy thời điểm tạo báo cáo văn bản. |
| 4 | NumPy xử lý ma trận ảnh, bit và mẫu ngẫu nhiên. |
| 5 | pandas giữ một hàng cho mỗi ảnh hoặc mỗi cặp, sau đó nhóm và xuất CSV. |
| 6 | pyplot vẽ biểu đồ và lưới ảnh. |
| 7 | MaxNLocator ép vạch chia trục đếm ảnh thành số nguyên. |
| 8 | Image mở và đổi hệ màu, ImageFile điều khiển cách Pillow xử lý ảnh thiếu dữ liệu. |
| 9 | display hiển thị bảng pandas ngay dưới ô Jupyter. |
| 11 | Ẩn cảnh báo trong kernel, kể cả cảnh báo thư viện có thể hữu ích khi chẩn đoán. Các ngoại lệ vẫn có thể dừng chương trình. |
| 12 | Đặt Pillow ở chế độ nghiêm với ảnh bị cắt cụt. |
| 13–14 | Đặt hình mặc định 100 điểm/inch, bật lưới trục với độ đậm 0,3 và cỡ chữ 10. Các hình chỉ định dpi riêng sẽ dùng giá trị riêng. |
| 16 | Chạy cả ba nguồn. Giá trị kaggle hoặc github chỉ chọn nhóm tương ứng. |
| 18–22 | Bắt đầu danh sách cấu hình. BananaID thuộc nhóm Kaggle, dir rỗng nên cần tìm đường dẫn chứa cả bananaid và ripeness. Không có repo hay nhánh con cần tải, bỏ đường dẫn augmented khi dò, không khai báo từ khóa loại riêng. |
| 23–26 | BananaImageBD cùng cơ chế. Hai từ khóa nhận đúng nhánh phát hiện độ chín trong bộ có cả bài toán giống chuối. Các trường github, paths, allow_aug, exclude có cùng nghĩa như nguồn đầu. |
| 27–33 | Khai báo nguồn GitHub và kết thúc danh sách. dir ban đầu chưa có, match rỗng, URL chỉ repo nguồn. Chỉ yêu cầu nhánh Real Dataset, loại khi chuỗi đường dẫn có varying illumination để tránh biến thể chỉnh sáng. allow_aug=False tham gia bước dò đường dẫn Kaggle, phần tải GitHub dựa vào paths/exclude. |
| 35 | Ràng buộc ba giá trị MODE, sai chính tả sẽ dừng sớm. |
| 36 | ACTIVE gồm mọi mục ở chế độ all hoặc những mục có group khớp. |
| 37–39 | In chế độ và tên nguồn được chọn, liệt kê phần bỏ qua hoặc “(không)” khi chuỗi rỗng, rồi ngắt dòng. |
| 41 | Dùng tối đa 6 bit khác trên dHash 64 bit cho EDA nội bộ và so chéo, tương đương 9,375%. Đây là quy tắc EDA cũ được kiểm tra lại ở cuối notebook. |
| 42 | Định xem tối đa tám ảnh mẫu cho mỗi lớp, vừa lưới 2×4 của ô 11. |
| 43 | Giá trị 0 khiến điều kiện cắt danh sách ở scan là sai, nên quét hết. Số dương giới hạn theo thứ tự đường dẫn đã sắp. |
| 45 | Ưu tiên /kaggle/working nếu có, nếu không thì ghi bên dưới thư mục làm việc hiện tại. |
| 46–47 | Ghép tên fingerprints và tạo cả thư mục cha nếu thiếu. exist_ok cho phép tái sử dụng vân tay giữa các lần chạy. |
| 49 | Tập hậu tố hợp lệ gồm JPEG, PNG, BMP, GIF, TIFF và WebP. Phần mở rộng chỉ giúp lập danh sách, bước verify kiểm tra nội dung sau. |
| 50 | Tập tên split công nhận các biến thể train/test/validation viết trong cấu trúc thư mục. |
| 52–54 | Tạo đường dẫn input và kiểm tra nó tồn tại trước khi in tiêu đề khảo sát. |
| 55–56 | In tên các mục cấp đầu theo thứ tự, giúp nhận diện nơi Kaggle gắn dữ liệu. |
| 57–58 | Duyệt đệ quy các thư mục con dưới từng mục, sắp xếp, lấy 12 mục đầu, in đường dẫn tương đối để rút ngắn cây minh họa. |
| 59–60 | Khi thiếu /kaggle/input, báo đang chạy ngoài Kaggle. Cấu hình dir ở trên vẫn cho phép dùng dữ liệu cục bộ. |

<details>
<summary>Xem 60 dòng mã gốc của ô 3</summary>

```text
  1 │ from pathlib import Path
  2 │ import hashlib, json, os, re, shutil, warnings
  3 │ from datetime import datetime
  4 │ import numpy as np
  5 │ import pandas as pd
  6 │ import matplotlib.pyplot as plt
  7 │ from matplotlib.ticker import MaxNLocator
  8 │ from PIL import Image, ImageFile
  9 │ from IPython.display import display
 10 │
 11 │ warnings.filterwarnings('ignore')
 12 │ ImageFile.LOAD_TRUNCATED_IMAGES = False
 13 │ plt.rcParams.update({'figure.dpi': 100, 'axes.grid': True,
 14 │                      'grid.alpha': .3, 'font.size': 10})
 15 │
 16 │ MODE = 'all'
 17 │
 18 │ DATASETS = [
 19 │     dict(name='BananaID', group='kaggle',
 20 │          dir='',
 21 │          match=['bananaid', 'ripeness'],
 22 │          github='', paths=[], allow_aug=False, exclude=[]),
 23 │     dict(name='BananaImageBD', group='kaggle',
 24 │          dir='',
 25 │          match=['bananaimagebd', 'banana ripeness detection dataset'],
 26 │          github='', paths=[], allow_aug=False, exclude=[]),
 27 │     dict(name='BananaRipeness_GitHub', group='github',
 28 │          dir='',
 29 │          match=[],
 30 │          github='https://github.com/luischuquim/BananaRipeness',
 31 │          paths=['Banana Images/Real Dataset'],
 32 │          allow_aug=False, exclude=['varying illumination']),
 33 │ ]
 34 │
 35 │ assert MODE in ('kaggle', 'github', 'all'), "MODE phải là 'kaggle', 'github' hoặc 'all'"
 36 │ ACTIVE = [d for d in DATASETS if MODE == 'all' or d['group'] == MODE]
 37 │ print(f"MODE = '{MODE}' → chạy: {', '.join(d['name'] for d in ACTIVE)}")
 38 │ print('Bỏ qua:', ', '.join(d['name'] for d in DATASETS if d not in ACTIVE) or '(không)')
 39 │ print()
 40 │
 41 │ NEAR_DUP_THR = 6
 42 │ SAMPLES_PER_CLASS = 8
 43 │ MAX_IMAGES = 0
 44 │
 45 │ WORK_DIR = Path('/kaggle/working') if Path('/kaggle/working').exists() else Path('.')
 46 │ FP_DIR = WORK_DIR / 'fingerprints'
 47 │ FP_DIR.mkdir(parents=True, exist_ok=True)
 48 │
 49 │ EXT = {'.jpg', '.jpeg', '.png', '.bmp', '.gif', '.tif', '.tiff', '.webp'}
 50 │ SPLIT_NAMES = {'train', 'training', 'test', 'testing', 'val', 'valid', 'validation'}
 51 │
 52 │ inp = Path('/kaggle/input')
 53 │ if inp.exists():
 54 │     print('Cây thư mục /kaggle/input:')
 55 │     for p in sorted(inp.iterdir()):
 56 │         print(' ', p.name)
 57 │         for q in sorted(x for x in p.rglob('*') if x.is_dir())[:12]:
 58 │             print('   ', q.relative_to(p))
 59 │ else:
 60 │     print('Không thấy /kaggle/input – đang chạy ngoài Kaggle')
```

</details>

<a id="o-5"></a>

### Ô 5 · Tải phần ảnh thật từ GitHub

| Dòng | Giải thích |
|---:|---|
| 1–2 | urllib.request gửi HTTPS, urllib.parse mã hóa đường dẫn, time đo thời gian/chờ thử lại. ThreadPoolExecutor dùng các luồng song song cho tác vụ tải. |
| 4–5 | Tối đa tám luồng tại vòng tải chính. Gửi User-Agent định danh chương trình trong các yêu cầu GitHub. Notebook không có benchmark để kết luận tám luồng tối ưu. |
| 7–10 | imgs_in duyệt đệ quy mọi mục dưới root và trả về các file có hậu tố trong EXT, miễn đường dẫn không chứa bất kỳ từ khóa loại nào, so không phân biệt hoa thường. Hàm dùng để kiểm kê đĩa sau tải. |
| 12–14 | gh_json mở request kèm UA, timeout 60 giây, dùng with đóng kết nối, giải mã JSON của phản hồi thành đối tượng Python. |
| 16–19 | gh_walk nhận owner/repo và danh sách thư mục gốc, khởi tạo danh sách file và bản sao danh sách chờ. Khi còn đường dẫn, lấy mục cuối để duyệt sâu. |
| 20 | Nối đường dẫn đã mã hóa ký tự đặc biệt, ví dụ dấu cách, vào GitHub Contents API. |
| 21–26 | Gọi API cho thư mục hiện tại. Nếu lỗi thì dừng với RuntimeError ghi rõ thư mục và lỗi, gợi ý chẩn đoán giới hạn yêu cầu khi thấy HTTP 403. Thông báo này không phân biệt hết mọi nguyên nhân 403. |
| 27–29 | Duyệt từng mục API trả về. Nếu là thư mục, thêm đường dẫn vào stack để mở sau. |
| 30–31 | Với mục còn lại có hậu tố ảnh, giữ path để tái tạo cây, download_url để lấy byte, size để đối chiếu. Nếu thiếu size, dùng 0. |
| 32–34 | In số ảnh đã liệt kê đè trên cùng dòng bằng ký tự trở về đầu dòng. Khi hết stack thì xuống dòng và trả toàn bộ mô tả file. |
| 36–39 | gh_get dựng đường dẫn đích dưới dest. Nếu file tồn tại và kích thước khớp, hoặc phía API không cung cấp kích thước, trả 0 để bỏ tải. File cùng kích thước có thể vẫn khác nội dung. |
| 40 | Tạo thư mục cha kể cả các tầng còn thiếu trước khi ghi ảnh. |
| 41–46 | Thử tối đa bốn lượt. Mỗi lượt mở URL thô với UA và timeout 120 giây, đọc toàn bộ byte, ghi vào đích và trả số byte đã nhận. Lượt tải mới chưa đối chiếu checksum hoặc kích thước sau ghi. |
| 47–49 | Lỗi thì chờ 2, 4, 6, 8 giây theo số lượt. Hết lượt vẫn lỗi thì trả −1 để phía gọi thu tên file cần thử tiếp. |
| 51–53 | Chỉ xử lý cấu hình đang hoạt động có URL GitHub và chưa chỉ định dir. continue chuyển sang nguồn kế tiếp. |
| 54–56 | Bỏ / cuối, bỏ phần giao thức + máy chủ và đuôi .git để lấy owner/repo. Dùng tên repo cuối làm thư mục con github_data rồi tạo nếu thiếu. |
| 58–61 | Dựng tên cache từ tên repo. Nếu đã có, đọc JSON và báo số mục. Cache không mã hóa paths hay phiên bản commit nên thay đổi phạm vi tải có thể cần danh sách mới. |
| 62–65 | Nếu thiếu cache, in đường dẫn sắp quét, liệt kê bằng gh_walk rồi lưu JSON cho lần sau. |
| 67–69 | Loại đường dẫn khớp exclude trước khi tính tổng byte/10⁶ và in số file, MB thập phân. Việc loại ở bước này diễn ra sau khi liệt kê API. |
| 71–74 | Ghi thời điểm, đặt đếm hoàn thành về 0 và danh sách lỗi rỗng. ex.map chạy gh_get trên các file với tám luồng, zip gắn kết quả theo đúng thứ tự với file, tăng đếm cho mỗi kết quả được nhận. |
| 75–78 | Giá trị âm được đưa vào failed. Cứ 200 kết quả hoặc đến mục cuối thì in tiến độ, số giây từ t0 và số lỗi. |
| 80–83 | Nếu còn file lỗi, báo số lượng rồi thử cả danh sách đó bằng bốn luồng. Mỗi gh_get lại có tối đa bốn lần thử, và danh sách mới chỉ còn mục trả mã âm. |
| 84–86 | Còn lỗi sau hai vòng thì ném RuntimeError, hướng dẫn chạy lại để tận dụng file hợp lệ đã tải. |
| 88–90 | Quét toàn bộ ảnh hiện có trong dest sau khi áp exclude, in số ảnh, tổng kích thước trên đĩa tính MB và số giây. File cũ đúng hậu tố còn trong dest cũng được đếm. |
| 91–92 | Lấy đường dẫn cha chung của các ảnh làm dir cho nguồn này, in ra để bước dò tiếp theo dùng trực tiếp. Điều này cần ít nhất một ảnh. |

<details>
<summary>Xem 92 dòng mã gốc của ô 5</summary>

```text
  1 │ import urllib.request, urllib.parse, time
  2 │ from concurrent.futures import ThreadPoolExecutor
  3 │
  4 │ GH_THREADS = 8
  5 │ UA = {'User-Agent': 'banana-eda-notebook'}
  6 │
  7 │ def imgs_in(root, exclude):
  8 │     return [p for p in root.rglob('*')
  9 │             if p.is_file() and p.suffix.lower() in EXT
 10 │             and not any(k.lower() in str(p).lower() for k in exclude)]
 11 │
 12 │ def gh_json(url):
 13 │     with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
 14 │         return json.load(r)
 15 │
 16 │ def gh_walk(repo, roots):
 17 │     files, stack = [], list(roots)
 18 │     while stack:
 19 │         p = stack.pop()
 20 │         url = f'https://api.github.com/repos/{repo}/contents/' + urllib.parse.quote(p)
 21 │         try:
 22 │             items = gh_json(url)
 23 │         except Exception as e:
 24 │             raise RuntimeError(f'Không liệt kê được {p}: {e}\n'
 25 │                                'Nếu báo 403 thì đã chạm giới hạn 60 request/giờ của GitHub, '
 26 │                                'đợi một lát rồi chạy lại (danh sách đã cache sẽ không gọi lại API).')
 27 │         for x in items:
 28 │             if x['type'] == 'dir':
 29 │                 stack.append(x['path'])
 30 │             elif Path(x['name']).suffix.lower() in EXT:
 31 │                 files.append({'path': x['path'], 'url': x['download_url'], 'size': x.get('size', 0)})
 32 │         print(f'  đã liệt kê {len(files):,} ảnh...', end='\r')
 33 │     print()
 34 │     return files
 35 │
 36 │ def gh_get(f, dest):
 37 │     out = dest / f['path']
 38 │     if out.exists() and (not f['size'] or out.stat().st_size == f['size']):
 39 │         return 0
 40 │     out.parent.mkdir(parents=True, exist_ok=True)
 41 │     for k in range(4):
 42 │         try:
 43 │             with urllib.request.urlopen(urllib.request.Request(f['url'], headers=UA), timeout=120) as r:
 44 │                 b = r.read()
 45 │             out.write_bytes(b)
 46 │             return len(b)
 47 │         except Exception:
 48 │             time.sleep(2 * (k + 1))
 49 │     return -1
 50 │
 51 │ for d in ACTIVE:
 52 │     if not d['github'] or d['dir']:
 53 │         continue
 54 │     repo = re.sub(r'https?://github\.com/|\.git$', '', d['github'].rstrip('/'))
 55 │     dest = WORK_DIR / 'github_data' / repo.split('/')[-1]
 56 │     dest.mkdir(parents=True, exist_ok=True)
 57 │
 58 │     cache = dest.parent / f'{repo.split("/")[-1]}_filelist.json'
 59 │     if cache.exists():
 60 │         files = json.loads(cache.read_text())
 61 │         print(f'[{d["name"]}] dùng lại danh sách đã cache: {len(files):,} ảnh')
 62 │     else:
 63 │         print(f'[{d["name"]}] liệt kê file trong {d["paths"]}')
 64 │         files = gh_walk(repo, d['paths'])
 65 │         cache.write_text(json.dumps(files))
 66 │
 67 │     files = [f for f in files if not any(k.lower() in f['path'].lower() for k in d['exclude'])]
 68 │     total_mb = sum(f['size'] for f in files) / 1e6
 69 │     print(f'Cần {len(files):,} ảnh, {total_mb:,.0f} MB')
 70 │
 71 │     t0, done, failed = time.time(), 0, []
 72 │     with ThreadPoolExecutor(GH_THREADS) as ex:
 73 │         for f, n in zip(files, ex.map(lambda f: gh_get(f, dest), files)):
 74 │             done += 1
 75 │             if n < 0:
 76 │                 failed.append(f)
 77 │             if done % 200 == 0 or done == len(files):
 78 │                 print(f'  {done:,}/{len(files):,}  ({time.time()-t0:.0f}s, lỗi {len(failed)})')
 79 │
 80 │     if failed:
 81 │         print(f'Tải lại {len(failed)} file lỗi...')
 82 │         with ThreadPoolExecutor(4) as ex:
 83 │             failed = [f for f, n in zip(failed, ex.map(lambda f: gh_get(f, dest), failed)) if n < 0]
 84 │     if failed:
 85 │         raise RuntimeError(f'{len(failed)} file vẫn tải không được sau 2 vòng – chạy lại cell này, '
 86 │                            'nó sẽ bỏ qua các file đã có và chỉ tải phần còn thiếu')
 87 │
 88 │     imgs = imgs_in(dest, d['exclude'])
 89 │     print(f'{d["name"]}: {len(imgs):,} ảnh, '
 90 │           f'{sum(p.stat().st_size for p in imgs)/1e6:,.0f} MB trong {time.time()-t0:.0f}s')
 91 │     d['dir'] = os.path.commonpath([str(p.parent) for p in imgs])
 92 │     print('  →', d['dir'])
```

</details>

<a id="o-7"></a>

### Ô 7 · Dò đường dẫn và chốt danh sách nguồn

| Dòng | Giải thích |
|---:|---|
| 1–4 | list_images trả danh sách đường dẫn được sắp thứ tự cho cả cây. Giữ file có hậu tố hợp lệ và không chứa từ khóa exclude ở bất kỳ vị trí nào của đường dẫn. Mặc định tuple rỗng giữ mọi đường dẫn đúng hậu tố. |
| 6–7 | img_count tái dùng chính bộ lọc trên và trả số phần tử, nên cùng định nghĩa ảnh với bước scan. |
| 9–11 | resolve ưu tiên dir cung cấp sẵn, chuyển thành chuỗi, bỏ khoảng trắng và dấu nháy bọc ngoài rồi tạo Path. Nhánh này trả ngay, chưa kiểm tra thư mục tồn tại. |
| 12–14 | Thiếu cả dir lẫn cây /kaggle/input thì trả None. Nếu có cây thì tạo danh sách ứng viên rỗng. |
| 15–18 | Duyệt các mục đệ quy, bỏ mục không phải thư mục, đưa đường dẫn về chữ thường để so khớp. |
| 19–24 | Giữ khi đủ MỌI từ khóa match, bỏ đường dẫn chứa augmented nếu allow_aug sai và bỏ bất kỳ đường dẫn chứa từ khóa exclude. Điều kiện augmented xét đường dẫn ứng viên, không tự loại mọi thư mục con augmented khi đếm một cây cha. |
| 25–28 | Tách ảnh trực tiếp và thư mục con trực tiếp. Có ảnh nhưng không có thư mục con thường là thư mục của một lớp, nên bỏ để EDA không coi đó là cả bộ. |
| 29–31 | Đếm ảnh dưới ứng viên còn lại, chỉ lưu khi có ảnh. Tuple giữ số lượng, độ sâu (số thành phần đường dẫn) và chính Path. |
| 32–35 | Không có ứng viên thì trả None. Sắp theo số ảnh giảm, nếu hòa ưu tiên độ sâu nhỏ hơn, trả đường dẫn của ứng viên đứng đầu. |
| 37–40 | DS chứa nguồn sẽ thực sự chạy. Với từng cấu hình ACTIVE, giải đường dẫn và đếm ảnh nếu đường dẫn tồn tại, còn lại ghi 0. |
| 41–42 | In tên căn trái 24 ký tự, số ảnh căn phải bảy ký tự và gốc. Có exclude thì ghi thêm các từ bị bỏ. |
| 43–46 | Nếu vừa có root vừa có ảnh, thêm tên/gốc/số ảnh/bộ lọc vào DS. Nếu không, in hướng dẫn điền dir thủ công. |
| 48–49 | Dừng khi DS rỗng, nếu có thì in số bộ EDA sắp nhận. Một nguồn thiếu không làm mất các nguồn còn lại. |

<details>
<summary>Xem 49 dòng mã gốc của ô 7</summary>

```text
  1 │ def list_images(root, exclude=()):
  2 │     return sorted(p for p in root.rglob('*')
  3 │                   if p.is_file() and p.suffix.lower() in EXT
  4 │                   and not any(k.lower() in str(p).lower() for k in exclude))
  5 │
  6 │ def img_count(d, exclude=()):
  7 │     return len(list_images(d, exclude))
  8 │
  9 │ def resolve(entry):
 10 │     if entry['dir']:
 11 │         return Path(str(entry['dir']).strip().strip('"').strip("'"))
 12 │     if not inp.exists():
 13 │         return None
 14 │     cands = []
 15 │     for p in inp.rglob('*'):
 16 │         if not p.is_dir():
 17 │             continue
 18 │         low = str(p).lower()
 19 │         if not all(k.lower() in low for k in entry['match']):
 20 │             continue
 21 │         if not entry['allow_aug'] and 'augmented' in low:
 22 │             continue
 23 │         if any(k.lower() in low for k in entry['exclude']):
 24 │             continue
 25 │         direct = [x for x in p.iterdir() if x.is_file() and x.suffix.lower() in EXT]
 26 │         sub = [x for x in p.iterdir() if x.is_dir()]
 27 │         if direct and not sub:
 28 │             continue
 29 │         n = img_count(p, entry['exclude'])
 30 │         if n:
 31 │             cands.append((n, len(p.parts), p))
 32 │     if not cands:
 33 │         return None
 34 │     cands.sort(key=lambda t: (-t[0], t[1]))
 35 │     return cands[0][2]
 36 │
 37 │ DS = []
 38 │ for d in ACTIVE:
 39 │     root = resolve(d)
 40 │     n = img_count(root, d['exclude']) if root and root.exists() else 0
 41 │     print(f'{d["name"]:<24} {n:>7,} ảnh  {root}'
 42 │           + (f'   (loại: {", ".join(d["exclude"])})' if d['exclude'] else ''))
 43 │     if root and n:
 44 │         DS.append(dict(name=d['name'], root=root, n_files=n, exclude=d['exclude']))
 45 │     else:
 46 │         print('   không tìm thấy – điền tay vào "dir" ở cell cấu hình rồi chạy lại')
 47 │
 48 │ assert DS, 'Chưa dataset nào được tìm thấy'
 49 │ print(f'\nSẽ chạy EDA cho {len(DS)} dataset')
```

</details>

<a id="o-9"></a>

### Ô 9 · Tính vân tay, đặc trưng và siêu dữ liệu

| Dòng | Giải thích |
|---:|---|
| 1 | Lập bảng 256 giá trị tra cứu. POP[x] là số bit 1 trong biểu diễn nhị phân của byte x, gói dưới uint8 vì kết quả tối đa 8. |
| 3–6 | to_bytes chuyển từng chuỗi hash hệ 16 thành số nguyên 64 bit không dấu. Ép dạng >u8 thứ tự byte lớn trước, làm vùng nhớ liên tục, lấy bytes rồi đọc lại thành uint8. reshape(-1,8) đặt mỗi vân tay trên một hàng tám byte. |
| 8–10 | near_pairs nhận một hoặc hai dãy hash, ngưỡng mặc định 6 và khối 512 hàng. Nếu một đầu vào rỗng, trả mảng số nguyên (0,3) đúng khuôn chỉ số A, B, khoảng cách. |
| 11–14 | Đổi dãy đầu sang byte. Thiếu hex2 nghĩa là so nội bộ nên dùng lại b1, nếu có thì đổi dãy thứ hai. out sẽ chứa các cặp của từng khối. |
| 15–17 | Lấy từng khối tối đa 512 ảnh bên A. Chèn trục độ dài 1 để XOR mỗi hàng khối với mọi hàng B trên tám byte. Tra POP và cộng theo trục byte bằng int16 được số bit khác từ 0 đến 64. Chia khối giảm bộ nhớ đỉnh, tổng so sánh vẫn bậc hai ở bài toán nội bộ. |
| 18–20 | Khi hai bên cùng một nguồn, với từng hàng cục bộ r đánh dấu các cột tới chỉ số toàn cục s+r bằng 999. Nhờ vậy bỏ đường chéo tự so và nửa ma trận đảo chiều; 999 vượt mọi khoảng cách thực. |
| 21–24 | where tìm mọi tọa độ bằng hoặc thấp hơn ngưỡng. Nếu có kết quả, cộng s để khôi phục index toàn cục rồi xếp [i,j,khoảng cách] thành ba cột. Nối các khối theo hàng hoặc trả mảng rỗng đúng kích thước. |
| 26–28 | clusters đếm theo thành phần liên thông. Ban đầu n ảnh là n tập, mỗi ảnh làm cha chính nó. Hàm con find truy gốc một ảnh. |
| 29–32 | Khi cha chưa bằng chính nút, đổi cha sang ông và dịch x lên, làm ngắn lần tìm sau. Đến gốc thì trả chỉ số đại diện. |
| 33–37 | Với từng cạnh, bỏ qua giá trị khoảng cách đã dùng khi lọc. Tìm gốc hai đầu đã ép về int, nối hai gốc khác nhau rồi trả một Series đại diện cho từng ảnh, gồm cả ảnh cô lập. Ví dụ A gần B và B gần C sẽ chung nhóm ngay cả khi A cách C quá ngưỡng. |
| 39–41 | parse_parts chuyển thư mục tương đối sang danh sách và tìm vị trí đầu tiên có tên split theo cấu hình, dùng None nếu không thấy. |
| 42–45 | Nếu không có split, mặc định split='all'. Với ảnh ở ngay gốc dùng lớp unknown, còn đường dẫn có thư mục thì lấy thư mục cuối làm lớp, các mức trước làm subset, sublabel để trống. |
| 46–48 | Nếu có split, giữ cách viết gốc. Nếu còn thư mục phía sau split, thư mục liền sau là lớp. Ghép phần trước split làm subset và các mức sau lớp thành sublabel. |
| 49 | Nếu split là phần tử cuối thì dùng thư mục ngay trước làm lớp nếu có, ngược lại dùng unknown. Các mức còn trước lớp tạo subset, không có sublabel. |
| 51–52 | bits_to_hex đóng gói dãy bool thành byte, diễn giải thứ tự big-endian và định dạng tối thiểu 16 chữ số hex có đệm 0, vừa 64 bit. |
| 54–57 | img_feats mở ảnh, ép RGB để thống nhất mode, thu về 128×128, đổi float32 và chia 255 để các kênh thuộc [0,1]. Thống kê cân mỗi pixel bằng nhau, resize vuông có thể đổi tỷ lệ hình. |
| 58–59 | Đổi bản RGB gốc sang xám Pillow và thu riêng thành 9×8 cho 8×8 so sánh ngang, 8×8 cho so độ sáng toàn ảnh. |
| 61–64 | g là trung bình cộng RGB tại từng pixel, khác ảnh xám L dùng để hash. Quy đổi a về ảnh 8 bit rồi chuyển HSV bằng Pillow. H nhân 360/255 ra độ, S và V chia 255. colored yêu cầu S>0,25 và V>0,2 để tránh điểm ít màu hoặc quá tối làm nhiễu sắc độ. |
| 66–69 | Mở bản ghi đặc trưng. brightness là trung bình g, contrast là độ lệch chuẩn toàn bộ g (NumPy mặc định ddof=0). R/G/B là trung bình theo không gian từng kênh. saturation ở đây là trung bình (maxRGB−minRGB) theo pixel, không phải trung bình kênh S của HSV. |
| 70 | hue_mean là trung bình số học các độ H ở pixel colored. Nếu không có pixel đạt điều kiện thì trả NaN. Vì H tuần hoàn, trung bình 1° và 359° theo công thức này ra 180°. |
| 71–72 | Vàng cần colored và 40≤H<70, xanh cần colored và 70≤H<170. Lấy mean của mặt nạ bool trên toàn bộ 128×128, nên mẫu số gồm cả nền. |
| 73 | Nâu cần 10≤H<40, S>0,2 và V≤0,45, dùng mặt nạ riêng. Ba cổng màu là quy ước của mã và có thể lệch theo ánh sáng/nền, không có thí nghiệm chọn các mốc ở ô này. |
| 74 | dark_frac đếm tỷ lệ g<0,2, bright_frac đếm g>0,8 trên toàn ảnh. Dấu bất đẳng thức chặt loại các giá trị đúng bằng ngưỡng. |
| 75 | dHash sinh bit 1 khi ô phải sáng hơn ô trái ở mỗi ô xám, ravel trải theo hàng, chuyển thành hex. Hai độ sáng bằng nhau cho bit 0. |
| 76 | aHash sinh bit 1 ở ô sáng hơn trung bình của cả lưới 8×8, trải và đóng gói theo cùng quy ước. |
| 78–81 | scan lập danh sách ảnh đã lọc. Khi MAX_IMAGES khác 0 thì chỉ lấy lát cắt đầu danh sách đã sắp, vì vậy thử nhanh với giới hạn dương có thể lệch lớp. |
| 82–84 | Tạo danh sách kết quả, đánh số từng đường dẫn. Bỏ thành phần tên file rồi giải các thư mục còn lại thành split, lớp, subset và sublabel. |
| 85–89 | Tạo một bản ghi kể cả khi file hỏng. Ghi đường dẫn, tên và các nhãn từ cây, hậu tố thường và kích thước chia 1.024 (KiB dù tên ghi kb). Khởi tạo rộng/cao/số kênh bằng NaN, mode/định dạng bằng None, valid=False, chưa có lỗi hay MD5. |
| 90–92 | Thử mở từng file và gọi verify để kiểm tra tính toàn vẹn theo khả năng plugin. Đây chưa phải việc giải mã toàn bộ pixel của ảnh ở mọi định dạng. |
| 93–96 | Mở lại sau verify để đọc kích thước, mode, định dạng và đếm các band làm số kênh. Đánh dấu hợp lệ rồi tính MD5 của byte file gốc thành chuỗi hex, vì vậy kể cả đổi metadata cũng có thể đổi MD5. |
| 97–99 | Khi một thao tác trong try lỗi, lưu tên loại lỗi và thông điệp. Hàng vẫn được append. Nếu chỉ đọc bytes tính MD5 lỗi sau khi valid=True thì cờ không được đặt lại. |
| 100–102 | Cứ thêm 2.000 file thì in tiến độ, sau vòng quét tạo DataFrame từ các hàng. |
| 103–106 | Tính tỷ số rộng/cao và megapixel bằng rộng×cao/10⁶. Ghi metadata.csv gồm cả hàng lỗi, bỏ chỉ số pandas, trả bảng cho EDA. |

<details>
<summary>Xem 106 dòng mã gốc của ô 9</summary>

```text
  1 │ POP = np.array([bin(i).count('1') for i in range(256)], np.uint8)
  2 │
  3 │ def to_bytes(hex_series):
  4 │     arr = np.array([int(h, 16) for h in hex_series], dtype=np.uint64)
  5 │     return np.frombuffer(np.ascontiguousarray(arr.astype('>u8')).tobytes(),
  6 │                          np.uint8).reshape(-1, 8)
  7 │
  8 │ def near_pairs(hex1, hex2=None, thr=NEAR_DUP_THR, chunk=512):
  9 │     if len(hex1) == 0 or (hex2 is not None and len(hex2) == 0):
 10 │         return np.zeros((0, 3), int)
 11 │     b1 = to_bytes(hex1)
 12 │     same = hex2 is None
 13 │     b2 = b1 if same else to_bytes(hex2)
 14 │     out = []
 15 │     for s in range(0, len(b1), chunk):
 16 │         blk = b1[s:s + chunk]
 17 │         d = POP[np.bitwise_xor(blk[:, None, :], b2[None, :, :])].sum(2, dtype=np.int16)
 18 │         if same:
 19 │             for r in range(len(blk)):
 20 │                 d[r, :s + r + 1] = 999
 21 │         i, j = np.where(d <= thr)
 22 │         if len(i):
 23 │             out.append(np.stack([i + s, j, d[i, j]], 1))
 24 │     return np.concatenate(out) if out else np.zeros((0, 3), int)
 25 │
 26 │ def clusters(n, pairs):
 27 │     parent = list(range(n))
 28 │     def find(x):
 29 │         while parent[x] != x:
 30 │             parent[x] = parent[parent[x]]
 31 │             x = parent[x]
 32 │         return x
 33 │     for i, j, _ in pairs:
 34 │         a, b = find(int(i)), find(int(j))
 35 │         if a != b:
 36 │             parent[a] = b
 37 │     return pd.Series([find(i) for i in range(n)])
 38 │
 39 │ def parse_parts(parts):
 40 │     parts = list(parts)
 41 │     i = next((k for k, p in enumerate(parts) if p.lower() in SPLIT_NAMES), None)
 42 │     if i is None:
 43 │         if not parts:
 44 │             return 'all', 'unknown', '', ''
 45 │         return 'all', parts[-1], '/'.join(parts[:-1]), ''
 46 │     split = parts[i]
 47 │     if i + 1 < len(parts):
 48 │         return split, parts[i + 1], '/'.join(parts[:i]), '/'.join(parts[i + 2:])
 49 │     return split, (parts[i - 1] if i else 'unknown'), '/'.join(parts[:max(i - 1, 0)]), ''
 50 │
 51 │ def bits_to_hex(bits):
 52 │     return f'{int.from_bytes(np.packbits(bits).tobytes(), "big"):016x}'
 53 │
 54 │ def img_feats(path):
 55 │     with Image.open(path) as im:
 56 │         rgb = im.convert('RGB')
 57 │         a = np.asarray(rgb.resize((128, 128)), np.float32) / 255
 58 │         g9 = np.asarray(rgb.convert('L').resize((9, 8)), np.float32)
 59 │         g8 = np.asarray(rgb.convert('L').resize((8, 8)), np.float32)
 60 │
 61 │     g = a.mean(2)
 62 │     hsv = np.asarray(Image.fromarray((a * 255).astype(np.uint8)).convert('HSV'), np.float32)
 63 │     hue, sat, val = hsv[:, :, 0] * 360 / 255, hsv[:, :, 1] / 255, hsv[:, :, 2] / 255
 64 │     colored = (sat > .25) & (val > .2)
 65 │
 66 │     return dict(
 67 │         brightness=g.mean(), contrast=g.std(),
 68 │         R=a[:, :, 0].mean(), G=a[:, :, 1].mean(), B=a[:, :, 2].mean(),
 69 │         saturation=(a.max(2) - a.min(2)).mean(),
 70 │         hue_mean=hue[colored].mean() if colored.any() else np.nan,
 71 │         yellow_frac=(colored & (hue >= 40) & (hue < 70)).mean(),
 72 │         green_frac=(colored & (hue >= 70) & (hue < 170)).mean(),
 73 │         brown_frac=((hue >= 10) & (hue < 40) & (sat > .2) & (val <= .45)).mean(),
 74 │         dark_frac=(g < .2).mean(), bright_frac=(g > .8).mean(),
 75 │         dhash=bits_to_hex((g9[:, 1:] > g9[:, :-1]).ravel()),
 76 │         ahash=bits_to_hex((g8 > g8.mean()).ravel()))
 77 │
 78 │ def scan(root, out_dir, exclude=()):
 79 │     paths = list_images(root, exclude)
 80 │     if MAX_IMAGES:
 81 │         paths = paths[:MAX_IMAGES]
 82 │     rows = []
 83 │     for i, p in enumerate(paths):
 84 │         sp, cls, sub, sublbl = parse_parts(p.relative_to(root).parts[:-1])
 85 │         r = dict(path=str(p), filename=p.name, split=sp, label=cls, subset=sub,
 86 │                  sublabel=sublbl,
 87 │                  ext=p.suffix.lower(), size_kb=p.stat().st_size / 1024,
 88 │                  w=np.nan, h=np.nan, ch=np.nan, mode=None, fmt=None,
 89 │                  valid=False, error=None, md5=None)
 90 │         try:
 91 │             with Image.open(p) as im:
 92 │                 im.verify()
 93 │             with Image.open(p) as im:
 94 │                 r.update(w=im.width, h=im.height, mode=im.mode,
 95 │                          fmt=im.format, ch=len(im.getbands()), valid=True)
 96 │             r['md5'] = hashlib.md5(p.read_bytes()).hexdigest()
 97 │         except Exception as e:
 98 │             r['error'] = f'{type(e).__name__}: {e}'
 99 │         rows.append(r)
100 │         if (i + 1) % 2000 == 0:
101 │             print(f'    {i+1:,}/{len(paths):,}')
102 │     df = pd.DataFrame(rows)
103 │     df['ratio'] = df.w / df.h
104 │     df['mpx'] = df.w * df.h / 1e6
105 │     df.to_csv(out_dir / 'metadata.csv', index=False)
106 │     return df
```

</details>

<a id="o-11"></a>

### Ô 11 · Lập thống kê cho một nguồn

| Dòng | Giải thích |
|---:|---|
| 1–5 | run_eda nhận một mục DS, lấy tên và gốc dữ liệu, tạo thư mục đầu ra theo tên bên dưới WORK_DIR, cho phép thư mục có sẵn, rồi in tên và đường dẫn giữa hai đường phân cách để nhận ra nguồn trong log. |
| 7–9 | scan ghi metadata theo bộ lọc riêng của nguồn (thiếu thì dùng tuple rỗng). Tạo ok bằng các hàng valid, sao chép rồi đánh lại index từ 0 để trùng vị trí mảng hash. In số file toàn bộ, hợp lệ và hiệu hai số là file lỗi. |
| 10–11 | Nếu có ít nhất một cờ valid=False, hiển thị tên và lý do lỗi của tối đa mười file đầu. |
| 13–15 | Lấy toàn bộ nhãn thư mục trong df và sắp tên để thứ tự màu ổn định. Lấy bảng màu tab10 rồi ánh xạ mỗi nhãn qua i modulo 10, quá mười lớp sẽ lặp màu. |
| 17–20 | Đếm file của mỗi cặp split và label, chuyển nhãn thành cột, ô thiếu điền 0. Đếm tổng từng lớp độc lập với split, lấy số lớn nhất chia nhỏ nhất làm imbalance, hiển thị bảng chéo. |
| 21–25 | In số lớp và imbalance làm tròn hai chữ số cùng danh sách split. Nếu có nhiều subset thì in số file mỗi subset. Lưu class_counts.csv có cả tên split ở index. Những thống kê này tính trên df, bao gồm file lỗi nếu có. |
| 27–30 | Mở hình 2×2 cỡ 14×9 inch, vẽ số file của từng lớp ở ô trên trái với màu đã gán. Lần qua chiều cao từng cột và in chính giá trị căn giữa trên đỉnh, chữ đậm. |
| 31–33 | Đặt tiêu đề, xoay nhãn trục ngang 20° và buộc vạch trục dọc là số nguyên vì đang đếm file. |
| 35–38 | Nếu có nhiều split, chuyển vị ct để nhãn nằm theo hàng, chia từng cột cho tổng của CHÍNH split đó rồi vẽ cột chồng ở ô trên phải, gắn tiêu đề và chú giải cỡ 8. Với biểu thức này tổng theo các lớp trong mỗi split bằng 1, dù tiêu đề viết “Tỷ lệ split trong từng lớp”. Chiều cao tổng một cột lớp thường khác 1. |
| 39–43 | Nếu chỉ có một split, vẽ tỷ trọng số file mỗi lớp bằng biểu đồ tròn, phần trăm một số lẻ, bắt đầu ở 90°, màu cố định theo lớp. Đặt tiêu đề và tắt lưới cho ô này. |
| 45–48 | Đếm hậu tố trên df, vẽ tỷ trọng từng hậu tố kèm tên/phần trăm và góc 90° ở ô dưới trái. Gắn tiêu đề định dạng file và tắt lưới. Hậu tố có thể khác định dạng do Pillow đọc từ nội dung. |
| 50–54 | Đếm các mode Pillow trên ok, vẽ cột màu xanh tím và ép nhãn mode thành chữ. Duyệt từng cột để ghi số ảnh lên đầu, cỡ 9, rồi gắn tiêu đề. |
| 55–58 | Đặt tên nguồn trên hình phân bố, chỉnh khoảng cách chống đè nhãn, lưu class_balance.png cắt lề thừa và hiển thị. |
| 60–63 | Chọn rộng, cao, tỷ lệ khung, megapixel và kích thước file. describe trên ok cho số lượng, trung bình, độ lệch chuẩn mẫu và các phân vị, chuyển vị và làm tròn để xem. Nhóm theo lớp, tính min/trung vị/mean/max rồi lưu size_summary.csv. |
| 64–66 | Đếm từng cặp (rộng,cao), sắp theo số ảnh giảm. In tiêu đề và năm độ phân giải có tần suất lớn nhất. |
| 68–70 | Mở hình 2×2 cỡ 14×9. zip ghép trục theo hàng với w,h,ratio,size_kb và bốn nhãn có đơn vị tương ứng. mpx không có histogram riêng ở đây. |
| 71–74 | Trên mỗi trục, lấy từng lớp để vẽ histogram mật độ với 40 bin và độ đục 0,55, cho phép nhìn chỗ các lớp chồng nhau. Từng lần hist xác định biên theo dữ liệu được truyền. Đặt tiêu đề và chú giải tên lớp. |
| 75–78 | Đặt tên hình phân bố kích thước/dung lượng của nguồn, chỉnh lề, lưu size_distributions.png và hiển thị. |
| 80–84 | Báo bắt đầu, gọi img_feats cho mọi path hợp lệ theo đúng thứ tự và lập bảng. Nối các cột đặc trưng với ok theo index. FEAT_COLS bỏ hai chuỗi dHash/aHash để các phép thống kê sau chỉ lấy trị số. Lưu valid_with_features.csv gồm cả hash. |
| 85–87 | Gom các ảnh theo label để tính trung bình và độ lệch chuẩn mẫu của từng đặc trưng trên ảnh trong lớp, lưu pixel_summary.csv và hiển thị với bốn số lẻ. |
| 89–91 | Tạo hình đặc trưng 2×3, cỡ 17×9. Ghép ba trục hàng trên với brightness, saturation và tỷ lệ vàng cùng tiêu đề tương ứng. |
| 92–95 | Đặt từng phân bố lớp lên cùng trục bằng histogram mật độ 30 bin, độ đục 0,55 và màu theo lớp, sau đó đặt tiêu đề, chú giải cỡ 8. |
| 97–100 | Tạo boxplot cho phân bố tỷ lệ nâu của từng nhãn ở ô dưới trái. patch_artist tạo hộp có bề mặt tô được. Lần theo các hộp với thứ tự LABELS để tô màu đúng. |
| 101–103 | Đặt vạch ngang tại vị trí hộp đánh từ 1, dán tên lớp xoay 20° và ghi tiêu đề về pixel nâu. Một pixel đạt ngưỡng nâu có thể thuộc nền. |
| 105–109 | Gộp theo nhãn lấy trung bình của ba kênh R,G,B và vẽ ba cột màu tương ứng ở ô dưới giữa. Đặt tiêu đề, trục tung cố định [0,1] vì đã chuẩn hóa, xoay tên lớp 20°. |
| 111–114 | Tính tương quan Pearson giữa các cột số qua các ảnh hợp lệ, dùng các quan sát khả dụng theo từng cặp. Vẽ heatmap xanh–đỏ đảo chiều, cố định thang −1 đến 1, đặt đủ vạch x và y cho từng đặc trưng. |
| 115–119 | Nhãn cột xoay 45° căn phải, nhãn hàng cỡ 8. Gắn tiêu đề tương quan, tắt lưới và thêm thang màu có bề rộng tương đối 0,046 để đọc hệ số. |
| 120–123 | Đặt tiêu đề chung theo nguồn, chỉnh khoảng trống, ghi pixel_analysis.png rồi hiện hình. |
| 125–129 | Dùng `f_classif`. Chọn nhãn và các đặc trưng số, thay giá trị vô hạn bằng NaN rồi loại hàng thiếu. Tách ma trận X và nhãn y trên cùng tập ảnh. |
| 130–131 | Dừng khi còn dưới hai lớp, số ảnh không lớn hơn số lớp hoặc mất hẳn một lớp sau lọc. |
| 132–133 | Tính F của từng đặc trưng theo nhãn. Bỏ p-value, tính trung bình của mỗi lớp trên cùng tập ảnh đủ dữ liệu. |
| 134–138 | Ghép tên đặc trưng, điểm F, lớp có trung bình nhỏ nhất và lớn nhất cùng giá trị tương ứng. Sắp giảm theo F. |
| 139–141 | In số ảnh đủ dữ liệu trên số ảnh hợp lệ, lưu `feature_separability.csv` và hiển thị bốn chữ số thập phân. |
| 143–149 | Chỉ vẽ điểm hữu hạn, đảo thứ tự để điểm F cao ở trên rồi lưu `feature_separability.png`. |

| 151–153 | Chọn mọi file trong nhóm trùng MD5 bằng keep=False (kể cả bản đầu) và sắp theo hash. Đếm số nhóm MD5 có hơn một ảnh, rồi đếm số MD5 phân biệt trên ok. |
| 154–157 | Đếm nhóm MD5 trải trên nhiều split và nhóm MD5 chứa nhiều nhãn. Tương tự đếm số nhóm trùng dHash khít và tổng số giá trị dHash khác nhau. Hai hash khác loại đo hai kiểu đồng nhất khác nhau. |
| 159–163 | In số nhóm MD5 lặp, số file nằm trong nhóm, số hash còn lại và tỷ lệ trên ok. In số nhóm/giá trị dHash trùng khít, số nhóm MD5 xuyên split rồi số nhóm MD5 xung đột nhãn. |
| 165–168 | near_pairs lấy cạnh nội bộ theo dHash 64/Pillow. clusters nối bắc cầu, nunique đếm số thành phần, kể cả ảnh đứng riêng. In số cặp, số thành phần và phần trăm trên ok. Cụm hoàn toàn phụ thuộc ngưỡng 6 bit, vì thế “ảnh thực sự khác nhau” trong log là diễn giải quá mạnh. |
| 170–172 | Có file trong nhóm MD5 lặp thì ghi duplicates.csv. Có cạnh gần thì bắt đầu dựng bảng chi tiết ở dòng sau. |
| 173–178 | Lập một hàng mỗi cặp. Cột thứ ba của pairs là khoảng cách, cột thứ nhất/thứ hai là index vào mảng tên, nhãn, split và path của ảnh A/B. Hai cặp có thể dùng chung một ảnh. |
| 179–183 | So nhãn hai đầu thành same_label. Sắp các cặp gần nhất lên đầu và lập lại index, lưu near_duplicates.csv, in số cạnh khác nhãn và ví dụ mười cặp đầu với khoảng cách/tên/lớp. |
| 184–186 | Nếu không có cạnh, tạo bảng rỗng với các cột được đọc ở các bước sau, để các phép kiểm tra và báo cáo vẫn chạy. |
| 188–192 | Mở hình 1×3 cỡ 17×4,5. Tạo bảng theo lớp gồm tổng ảnh hợp lệ, số MD5 khác nhau và số dHash khít khác nhau trong chính lớp đó. |
| 193–196 | Vẽ ba cột cạnh nhau theo lớp bằng ba màu, đặt tiêu đề, nghiêng nhãn 20° và hiện chú giải cỡ 8. |
| 198–202 | Nếu có cặp, dùng các biên nguyên từ 0 tới ngưỡng+1 tạo bin cho mỗi khoảng cách đã nhận. Căn bin trái, dùng 80% bề rộng, màu hồng rồi đặt tiêu đề và tên trục Hamming. |
| 203–205 | Khi không có cạnh thì ghi thông báo tại (0,5,0,5), căn giữa trên trục giữa, gắn tiêu đề chung về gần trùng. |
| 207–211 | Chia n ảnh thành số thành phần và n trừ số thành phần, tức số file dư nếu giữ một file mỗi cụm. Vẽ tỷ trọng với số lượng, phần trăm một số lẻ và hai màu, đặt tiêu đề và tắt lưới. |
| 212–215 | Đặt tiêu đề theo nguồn, chỉnh lề, lưu duplicate_analysis.png rồi hiện hình. |
| 217–220 | Nếu có cạnh, lấy tối đa ba hàng đầu sau khi sắp theo khoảng cách. Mỗi hàng hình là một cặp hai cột, chiều cao 3,4 inch/cặp. np.atleast_2d giữ cách truy cập [r,c] kể cả khi chỉ có một cặp. |
| 221–227 | Duyệt cặp để lấy số hàng hình, rồi duyệt hai bộ (path,label,filename) để lấy cột tương ứng. Mở file, đổi RGB để hiển thị, ghi nhãn/tên và Hamming, tắt trục cho ảnh. |
| 228–231 | Gắn tiêu đề những cặp gần nhất, chỉnh bố cục, lưu duplicate_samples.png và hiển thị. Đây là ví dụ xếp theo khoảng cách nên không phải mẫu ngẫu nhiên các cặp. |
| 233–237 | Dùng bộ sinh số ngẫu nhiên seed 231 để mỗi lần với cùng thứ tự dữ liệu cho cùng mẫu. Với mỗi lớp, lọc hàng hợp lệ, bỏ qua lớp không có hàng. |
| 238–241 | Chọn không hoàn lại số ảnh nhỏ hơn giữa 8 (giá trị mặc định) và số ảnh có. iloc lấy hàng theo vị trí, tạo lưới 2×4 rồi ghép từng trục với một ảnh mẫu. Lưới vẫn chỉ có tám trục khi thay SAMPLES_PER_CLASS. |
| 242–247 | Mở từng ảnh, đổi RGB để vẽ, gắn tên và kích thước ban đầu rồi ẩn trục. Với lớp ít hơn tám ảnh, duyệt các trục thừa và ẩn nốt. |
| 248–252 | Đặt tiêu đề có nguồn và nhãn, chỉnh lề, thay chuỗi ký tự ngoài tập chữ ASCII/số/gạch dưới/gạch nối bằng gạch dưới để tạo tên samples_<lớp>.png. Lưu hình và hiển thị. |
| 254–256 | Chọn các cột vân tay và siêu dữ liệu cần cho so chéo, sao chép bảng, thêm dataset làm cột đầu rồi lưu <nguồn>_fingerprints.csv vào thư mục chung. |
| 258–261 | Trả từ điển phục vụ các ô sau. Gồm định danh và nơi ghi, bộ lọc, toàn bộ file df, ảnh hợp lệ có đặc trưng ok, nhãn, bảng đếm và imbalance, bảng xếp hạng, cặp gần, nhóm MD5, bảng kích thước và danh sách đặc trưng. |
| 262–264 | Gói tiếp số nhóm MD5 lặp, số MD5 phân biệt, số dHash khít phân biệt, số cụm gần, số nhóm MD5 xuyên split và đa nhãn. Không có thao tác xóa ảnh hay tạo split ở đây. |

<details>
<summary>Xem 264 dòng mã gốc của ô 11</summary>

```text
  1 │ def run_eda(entry):
  2 │     name, root = entry['name'], entry['root']
  3 │     out = WORK_DIR / name
  4 │     out.mkdir(parents=True, exist_ok=True)
  5 │     print(f'\n{"="*90}\n{name}  –  {root}\n{"="*90}')
  6 │
  7 │     df = scan(root, out, entry.get('exclude', ()))
  8 │     ok = df[df.valid].copy().reset_index(drop=True)
  9 │     print(f'Tổng {len(df):,} file | hợp lệ {len(ok):,} | lỗi {len(df)-len(ok):,}')
 10 │     if (~df.valid).any():
 11 │         display(df.loc[~df.valid, ['filename', 'error']].head(10))
 12 │
 13 │     LABELS = sorted(df.label.unique())
 14 │     cmap = plt.get_cmap('tab10')
 15 │     COLORS = {l: cmap(i % 10) for i, l in enumerate(LABELS)}
 16 │
 17 │     ct = df.groupby(['split', 'label']).size().unstack(fill_value=0)
 18 │     totals = df.label.value_counts()
 19 │     imbalance = totals.max() / totals.min()
 20 │     display(ct)
 21 │     print(f'Số lớp {len(totals)} | imbalance {imbalance:.2f}x | '
 22 │           f'split: {", ".join(sorted(df.split.unique()))}')
 23 │     if df.subset.nunique() > 1:
 24 │         print('Subset:', dict(df.subset.value_counts()))
 25 │     ct.to_csv(out / 'class_counts.csv')
 26 │
 27 │     fig, axes = plt.subplots(2, 2, figsize=(14, 9))
 28 │     axes[0, 0].bar(totals.index, totals.values, color=[COLORS[c] for c in totals.index])
 29 │     for i, v in enumerate(totals.values):
 30 │         axes[0, 0].text(i, v, f'{v:,}', ha='center', va='bottom', fontweight='bold')
 31 │     axes[0, 0].set_title('Số lượng ảnh / lớp')
 32 │     axes[0, 0].tick_params(axis='x', rotation=20)
 33 │     axes[0, 0].yaxis.set_major_locator(MaxNLocator(integer=True))
 34 │
 35 │     if df.split.nunique() > 1:
 36 │         (ct.T / ct.T.sum()).plot.bar(ax=axes[0, 1], stacked=True)
 37 │         axes[0, 1].set_title('Tỷ lệ split trong từng lớp')
 38 │         axes[0, 1].legend(fontsize=8)
 39 │     else:
 40 │         axes[0, 1].pie(totals.values, labels=totals.index, autopct='%.1f%%',
 41 │                        startangle=90, colors=[COLORS[c] for c in totals.index])
 42 │         axes[0, 1].set_title('Tỷ trọng các lớp (chưa chia split)')
 43 │         axes[0, 1].grid(False)
 44 │
 45 │     ext_ct = df.ext.value_counts()
 46 │     axes[1, 0].pie(ext_ct, labels=ext_ct.index, autopct='%.1f%%', startangle=90)
 47 │     axes[1, 0].set_title('Định dạng file')
 48 │     axes[1, 0].grid(False)
 49 │
 50 │     mode_ct = ok['mode'].value_counts()
 51 │     axes[1, 1].bar(mode_ct.index.astype(str), mode_ct.values, color='#8da0cb')
 52 │     for i, v in enumerate(mode_ct.values):
 53 │         axes[1, 1].text(i, v, f'{v:,}', ha='center', va='bottom', fontsize=9)
 54 │     axes[1, 1].set_title('Color mode')
 55 │     fig.suptitle(f'{name} – phân bố lớp & định dạng', fontweight='bold')
 56 │     plt.tight_layout()
 57 │     fig.savefig(out / 'class_balance.png', bbox_inches='tight')
 58 │     plt.show()
 59 │
 60 │     stats_cols = ['w', 'h', 'ratio', 'mpx', 'size_kb']
 61 │     display(ok[stats_cols].describe().T.round(2))
 62 │     summary = ok.groupby('label')[stats_cols].agg(['min', 'median', 'mean', 'max'])
 63 │     summary.to_csv(out / 'size_summary.csv')
 64 │     top_res = ok.groupby(['w', 'h']).size().sort_values(ascending=False)
 65 │     print('5 kích thước phổ biến nhất:')
 66 │     print(top_res.head().to_string())
 67 │
 68 │     fig, axes = plt.subplots(2, 2, figsize=(14, 9))
 69 │     for ax, col, t in zip(axes.ravel(), ['w', 'h', 'ratio', 'size_kb'],
 70 │                           ['Width (px)', 'Height (px)', 'Aspect Ratio', 'File Size (KB)']):
 71 │         for lbl, grp in ok.groupby('label'):
 72 │             ax.hist(grp[col], bins=40, alpha=.55, label=lbl, color=COLORS[lbl], density=True)
 73 │         ax.set_title(t)
 74 │         ax.legend(fontsize=8)
 75 │     fig.suptitle(f'{name} – kích thước & dung lượng', fontweight='bold')
 76 │     plt.tight_layout()
 77 │     fig.savefig(out / 'size_distributions.png', bbox_inches='tight')
 78 │     plt.show()
 79 │
 80 │     print('Trích đặc trưng pixel & hash thị giác...')
 81 │     feats = pd.DataFrame([img_feats(p) for p in ok.path])
 82 │     ok = pd.concat([ok, feats], axis=1)
 83 │     FEAT_COLS = [c for c in feats.columns if c not in ('dhash', 'ahash')]
 84 │     ok.to_csv(out / 'valid_with_features.csv', index=False)
 85 │     pxs = ok.groupby('label')[FEAT_COLS].agg(['mean', 'std'])
 86 │     pxs.to_csv(out / 'pixel_summary.csv')
 87 │     display(pxs.round(4))
 88 │
 89 │     fig, axes = plt.subplots(2, 3, figsize=(17, 9))
 90 │     for ax, col, t in zip(axes[0], ['brightness', 'saturation', 'yellow_frac'],
 91 │                           ['Brightness', 'Saturation', 'Tỷ lệ pixel vàng']):
 92 │         for lbl, grp in ok.groupby('label'):
 93 │             ax.hist(grp[col], bins=30, alpha=.55, label=lbl, color=COLORS[lbl], density=True)
 94 │         ax.set_title(t)
 95 │         ax.legend(fontsize=8)
 96 │
 97 │     bp = axes[1, 0].boxplot([ok.loc[ok.label == l, 'brown_frac'] for l in LABELS],
 98 │                             patch_artist=True)
 99 │     for patch, l in zip(bp['boxes'], LABELS):
100 │         patch.set_facecolor(COLORS[l])
101 │     axes[1, 0].set_xticks(range(1, len(LABELS) + 1))
102 │     axes[1, 0].set_xticklabels(LABELS, rotation=20)
103 │     axes[1, 0].set_title('Tỷ lệ pixel nâu (vết chín) theo lớp')
104 │
105 │     ok.groupby('label')[['R', 'G', 'B']].mean().plot.bar(
106 │         ax=axes[1, 1], color=['#e41a1c', '#4daf4a', '#377eb8'])
107 │     axes[1, 1].set_title('Mean RGB / lớp')
108 │     axes[1, 1].set_ylim(0, 1)
109 │     axes[1, 1].tick_params(axis='x', rotation=20)
110 │
111 │     corr = ok[FEAT_COLS].corr()
112 │     im_ax = axes[1, 2].imshow(corr, cmap='RdBu_r', vmin=-1, vmax=1)
113 │     axes[1, 2].set_xticks(range(len(FEAT_COLS)))
114 │     axes[1, 2].set_yticks(range(len(FEAT_COLS)))
115 │     axes[1, 2].set_xticklabels(FEAT_COLS, rotation=45, ha='right', fontsize=8)
116 │     axes[1, 2].set_yticklabels(FEAT_COLS, fontsize=8)
117 │     axes[1, 2].set_title('Feature Correlation')
118 │     axes[1, 2].grid(False)
119 │     fig.colorbar(im_ax, ax=axes[1, 2], fraction=.046)
120 │     fig.suptitle(f'{name} – đặc trưng pixel', fontweight='bold')
121 │     plt.tight_layout()
122 │     fig.savefig(out / 'pixel_analysis.png', bbox_inches='tight')
123 │     plt.show()
124 │
125 │     # ANOVA một yếu tố. Dùng chung các ảnh đủ dữ liệu để so sánh các đặc trưng.
126 │     from sklearn.feature_selection import f_classif
127 │     data = ok[['label', *FEAT_COLS]].replace([np.inf, -np.inf], np.nan).dropna()
128 │     X = data[FEAT_COLS]
129 │     y = data['label']
130 │     if y.nunique() < 2 or len(y) <= y.nunique() or y.nunique() != ok.label.nunique():
131 │         raise ValueError('Không đủ ảnh hợp lệ cho ANOVA ở tất cả các lớp.')
132 │     scores, _ = f_classif(X, y)
133 │     means = data.groupby('label', observed=True)[FEAT_COLS].mean()
134 │     sep = pd.DataFrame({
135 │         'feature': FEAT_COLS, 'score': scores,
136 │         'lo_class': means.idxmin().values, 'lo': means.min().values,
137 │         'hi_class': means.idxmax().values, 'hi': means.max().values,
138 │     }).sort_values('score', ascending=False).reset_index(drop=True)
139 │     print(f'ANOVA F-score trên {len(data)}/{len(ok)} ảnh. Xếp hạng trong từng nguồn.')
140 │     sep.to_csv(out / 'feature_separability.csv', index=False)
141 │     display(sep.round(4))
142 │
143 │     fig, ax = plt.subplots(figsize=(9, 4))
144 │     bars = sep[np.isfinite(sep.score)]
145 │     ax.barh(bars.feature[::-1], bars.score[::-1], color='#66c2a5')
146 │     ax.set_title(f'{name} – ANOVA F-score theo đặc trưng')
147 │     plt.tight_layout()
148 │     fig.savefig(out / 'feature_separability.png', bbox_inches='tight')
149 │     plt.show()
150 │
151 │     dups = ok[ok.duplicated('md5', keep=False)].sort_values('md5')
152 │     n_md5_dup_groups = int((ok.groupby('md5').size() > 1).sum())
153 │     n_unique_md5 = int(ok.md5.nunique())
154 │     leak_groups = int((ok.groupby('md5').split.nunique() > 1).sum())
155 │     conflict_groups = int((ok.groupby('md5').label.nunique() > 1).sum())
156 │     dhash_dup_groups = int((ok.groupby('dhash').size() > 1).sum())
157 │     n_unique_dhash = int(ok.dhash.nunique())
158 │
159 │     print(f'MD5 trùng: {n_md5_dup_groups} nhóm / {len(dups):,} file → còn {n_unique_md5:,} unique '
160 │           f'({n_unique_md5/len(ok)*100:.1f}%)')
161 │     print(f'dhash trùng khít: {dhash_dup_groups} nhóm → {n_unique_dhash:,} ảnh khác nhau về thị giác')
162 │     print(f'Nhóm MD5 nằm ở nhiều split (leakage): {leak_groups}')
163 │     print(f'Nhóm MD5 bị gán nhiều nhãn: {conflict_groups}')
164 │
165 │     pairs = near_pairs(ok.dhash.values)
166 │     n_visual_unique = int(clusters(len(ok), pairs).nunique())
167 │     print(f'Cặp gần trùng (Hamming ≤ {NEAR_DUP_THR}): {len(pairs):,} → '
168 │           f'{n_visual_unique:,} ảnh thực sự khác nhau ({n_visual_unique/len(ok)*100:.1f}%)')
169 │
170 │     if len(dups):
171 │         dups.to_csv(out / 'duplicates.csv', index=False)
172 │     if len(pairs):
173 │         nd = pd.DataFrame({
174 │             'dist': pairs[:, 2],
175 │             'file_a': ok.filename.values[pairs[:, 0]], 'label_a': ok.label.values[pairs[:, 0]],
176 │             'split_a': ok.split.values[pairs[:, 0]], 'path_a': ok.path.values[pairs[:, 0]],
177 │             'file_b': ok.filename.values[pairs[:, 1]], 'label_b': ok.label.values[pairs[:, 1]],
178 │             'split_b': ok.split.values[pairs[:, 1]], 'path_b': ok.path.values[pairs[:, 1]]})
179 │         nd['same_label'] = nd.label_a == nd.label_b
180 │         nd = nd.sort_values('dist').reset_index(drop=True)
181 │         nd.to_csv(out / 'near_duplicates.csv', index=False)
182 │         print(f'Cặp gần trùng nhưng KHÁC NHÃN: {int((~nd.same_label).sum()):,}')
183 │         display(nd.head(10)[['dist', 'label_a', 'file_a', 'label_b', 'file_b']])
184 │     else:
185 │         nd = pd.DataFrame(columns=['dist', 'label_a', 'label_b', 'path_a', 'path_b',
186 │                                    'file_a', 'file_b', 'same_label'])
187 │
188 │     fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
189 │     per_label = pd.DataFrame({
190 │         'tổng': ok.groupby('label').size(),
191 │         'unique MD5': ok.groupby('label').md5.nunique(),
192 │         'unique dhash': ok.groupby('label').dhash.nunique()})
193 │     per_label.plot.bar(ax=axes[0], color=['#bbbbbb', '#66c2a5', '#fc8d62'])
194 │     axes[0].set_title('Tổng vs unique theo lớp')
195 │     axes[0].tick_params(axis='x', rotation=20)
196 │     axes[0].legend(fontsize=8)
197 │
198 │     if len(nd):
199 │         axes[1].hist(nd.dist, bins=range(0, NEAR_DUP_THR + 2),
200 │                      color='#e78ac3', align='left', rwidth=.8)
201 │         axes[1].set_title(f'Phân bố Hamming (≤ {NEAR_DUP_THR})')
202 │         axes[1].set_xlabel('Hamming distance')
203 │     else:
204 │         axes[1].text(.5, .5, 'Không có cặp gần trùng', ha='center', va='center')
205 │         axes[1].set_title('Gần trùng')
206 │
207 │     sizes = [n_visual_unique, len(ok) - n_visual_unique]
208 │     axes[2].pie(sizes, labels=[f'Khác nhau\n{sizes[0]:,}', f'Trùng/gần trùng\n{sizes[1]:,}'],
209 │                 autopct='%.1f%%', startangle=90, colors=['#66c2a5', '#fc8d62'])
210 │     axes[2].set_title('Tỷ lệ ảnh thực sự khác nhau')
211 │     axes[2].grid(False)
212 │     fig.suptitle(f'{name} – trùng lặp nội bộ', fontweight='bold')
213 │     plt.tight_layout()
214 │     fig.savefig(out / 'duplicate_analysis.png', bbox_inches='tight')
215 │     plt.show()
216 │
217 │     if len(nd):
218 │         show = nd.head(3)
219 │         fig, axes = plt.subplots(len(show), 2, figsize=(7, 3.4 * len(show)))
220 │         axes = np.atleast_2d(axes)
221 │         for r, (_, row) in enumerate(show.iterrows()):
222 │             for c, (pth, lb, fn) in enumerate([(row.path_a, row.label_a, row.file_a),
223 │                                                (row.path_b, row.label_b, row.file_b)]):
224 │                 with Image.open(pth) as im:
225 │                     axes[r, c].imshow(im.convert('RGB'))
226 │                 axes[r, c].set_title(f'{lb} / {fn}\nHamming = {row.dist}', fontsize=8)
227 │                 axes[r, c].axis('off')
228 │         fig.suptitle(f'{name} – các cặp gần trùng nhất', fontweight='bold')
229 │         plt.tight_layout()
230 │         fig.savefig(out / 'duplicate_samples.png', bbox_inches='tight')
231 │         plt.show()
232 │
233 │     rng = np.random.default_rng(231)
234 │     for lbl in LABELS:
235 │         sub = ok[ok.label == lbl]
236 │         if not len(sub):
237 │             continue
238 │         idx = rng.choice(len(sub), min(SAMPLES_PER_CLASS, len(sub)), replace=False)
239 │         samples = sub.iloc[idx]
240 │         fig, axes = plt.subplots(2, 4, figsize=(14, 7))
241 │         for ax, (_, row) in zip(axes.ravel(), samples.iterrows()):
242 │             with Image.open(row.path) as im:
243 │                 ax.imshow(im.convert('RGB'))
244 │             ax.set_title(f'{row.filename}\n{int(row.w)}×{int(row.h)}', fontsize=8)
245 │             ax.axis('off')
246 │         for ax in axes.ravel()[len(samples):]:
247 │             ax.axis('off')
248 │         fig.suptitle(f'{name} – samples: {lbl}', fontweight='bold')
249 │         plt.tight_layout()
250 │         fig.savefig(out / f'samples_{re.sub(r"[^0-9A-Za-z_-]+", "_", lbl)}.png',
251 │                     bbox_inches='tight')
252 │         plt.show()
253 │
254 │     fp = ok[['filename', 'split', 'label', 'md5', 'dhash', 'ahash', 'w', 'h', 'path']].copy()
255 │     fp.insert(0, 'dataset', name)
256 │     fp.to_csv(FP_DIR / f'{name}_fingerprints.csv', index=False)
257 │
258 │     return dict(name=name, root=root, out=out, exclude=list(entry.get('exclude', ())),
259 │                 df=df, ok=ok, labels=LABELS,
260 │                 ct=ct, totals=totals, imbalance=imbalance, sep=sep, nd=nd,
261 │                 dups=dups, top_res=top_res, feat_cols=FEAT_COLS,
262 │                 n_md5_dup_groups=n_md5_dup_groups, n_unique_md5=n_unique_md5,
263 │                 n_unique_dhash=n_unique_dhash, n_visual_unique=n_visual_unique,
264 │                 leak_groups=leak_groups, conflict_groups=conflict_groups)
```

</details>

<a id="o-12"></a>

### Ô 12 · Chạy run_eda cho mọi nguồn

| Dòng | Giải thích |
|---:|---|
| 1–4 | Tạo RES rỗng. Lần qua các nguồn đã tìm được trong DS, gọi run_eda rồi lưu kết quả theo tên nguồn để ô 14–25 dùng lại. Cuối cùng in các tên khóa đã hoàn tất. Chạy lại ô này lập lại RES và ghi các file cùng tên. |

<details>
<summary>Xem 4 dòng mã gốc của ô 12</summary>

```text
  1 │ RES = {}
  2 │ for entry in DS:
  3 │     RES[entry['name']] = run_eda(entry)
  4 │ print('\nXong EDA cho:', ', '.join(RES))
```

</details>

<a id="o-14"></a>

### Ô 14 · So trùng giữa các nguồn

| Dòng | Giải thích |
|---:|---|
| 1 | Tạo hai danh sách, một danh sách chứa thống kê mỗi cặp nguồn, một danh sách chứa từng cặp ảnh cụ thể. |
| 3–5 | SRC ban đầu ánh xạ tên nguồn hiện chạy tới bảng ảnh hợp lệ. Duyệt các CSV vân tay trong thư mục chung theo tên, bỏ phần hậu tố _fingerprints ở tên để nhận diện nguồn. |
| 6–8 | Nếu nguồn chưa có trong RAM, đọc CSV cũ bằng pandas và in thông báo số ảnh nạp. Nếu có thì ưu tiên dữ liệu mới. Cache vì thế có thể tham gia kết quả dù nguồn được bỏ qua ở MODE hiện tại. |
| 10–13 | Lấy danh sách nguồn. Nếu ít hơn hai nguồn, in nguyên nhân chưa so chéo được và hướng dẫn chạy nhóm còn lại hoặc all trong một phiên. |
| 15–18 | Duyệt các cặp vị trí i<j để mỗi cặp nguồn chỉ xuất hiện một lần. Bỏ cặp nếu cả hai chỉ đến từ cache cũ. |
| 19–23 | Lấy từ điển kết quả A, B khi nguồn đang có trong RES, nếu thiếu thì tạo bản tối giản mang tên. setdefault bảo đảm khóa name. oa và ob trỏ tới bảng ảnh của hai nguồn trong SRC. |
| 24–25 | Lấy giao hai tập giá trị MD5 rồi hai tập giá trị dHash. Độ dài giao đếm hash phân biệt chung giữa nguồn, không phải số cặp ảnh file. |
| 26–28 | Truyền riêng dHash hai nguồn cho near_pairs để so mọi kết hợp. Đếm số index ảnh A và B khác nhau trong các cặp, trả 0 cho từng phía khi không có cặp. |
| 30–34 | In tên và kích thước hai nguồn, số hash trùng khít và số cạnh gần. Chia số ảnh có ít nhất một cạnh của từng phía cho tổng ảnh của chính phía đó để in hai phần trăm riêng. |
| 36–42 | Thêm một hàng tổng hợp gồm tên hai bên, cỡ mẫu, số MD5/dHash khít, số cạnh gần, số ảnh khác nhau tham gia mỗi bên và hai tỷ lệ làm tròn hai chữ số. |
| 44–51 | Khi có cặp, dựng det. Mỗi hàng gắn tên hai nguồn, khoảng cách, tên file, nhãn, đường dẫn A/B theo hai index tương ứng. Cho det vào danh sách để lát sau ghép mọi cặp nguồn. |
| 52–53 | In tiêu đề rồi hiển thị crosstab nhãn A × nhãn B. Mỗi ô bảng đếm cạnh, một ảnh có thể đóng góp nhiều lần. |
| 55–56 | Chuyển danh sách hàng tổng hợp thành DataFrame và hiển thị. |
| 58–60 | Nếu có bảng chi tiết, nối theo hàng, sắp gần nhất trước và đánh lại index. Nếu chưa có bảng nào thì tạo khung rỗng đúng các cột dataset, khoảng cách, nhãn, tên, path. |
| 62–66 | Với từng nguồn CHẠY lần này, ghi bản sao thống kê tổng hợp cross_dataset_overlap.csv nếu có hàng tổng hợp, ghi cặp chi tiết cross_dataset_pairs.csv nếu có cạnh. Các CSV của các nguồn chứa cùng bảng toàn cục. |
| 68–70 | Khi có cặp chi tiết, kiểm tra cả hai path tồn tại trên đĩa. Lọc theo cả hai điều kiện, lấy tối đa bốn cặp gần nhất có thể mở ảnh, hữu ích khi vân tay đọc từ phiên cũ. |
| 71–74 | Chỉ dựng hình nếu có cả CD và mẫu xem được. Mỗi hàng gồm hai cột và cao 3,4 inch, ép axes thành mảng 2D rồi đánh số các hàng mẫu. |
| 75–80 | Xét cả hai đầu cặp, tạo nhãn từ nguồn và lớp. Mở file, chuyển RGB, hiển thị, đặt tiêu đề có Hamming rồi tắt trục ảnh. |
| 81–85 | Đặt tiêu đề chung, căn lề, ghi cùng hình cross_dataset_samples.png vào mỗi thư mục nguồn trong RES rồi hiển thị một lần. |
| 86–87 | Nhánh còn lại in thông báo không có cặp. Nếu có cạnh trong CD nhưng toàn bộ path cũ không còn tồn tại thì cùng thông báo này xuất hiện, cần đọc bảng để phân biệt. |

<details>
<summary>Xem 87 dòng mã gốc của ô 14</summary>

```text
  1 │ CROSS, CROSS_DETAIL = [], []
  2 │
  3 │ SRC = {k: v['ok'] for k, v in RES.items()}
  4 │ for f in sorted(FP_DIR.glob('*_fingerprints.csv')):
  5 │     nm = f.stem.replace('_fingerprints', '')
  6 │     if nm not in SRC:
  7 │         SRC[nm] = pd.read_csv(f)
  8 │         print(f'Nạp vân tay lần chạy trước: {nm} ({len(SRC[nm]):,} ảnh)')
  9 │
 10 │ names = list(SRC)
 11 │ if len(names) < 2:
 12 │     print('Chỉ có 1 dataset trong session này – chưa có gì để so chéo.')
 13 │     print("Chạy tiếp MODE còn lại trong CÙNG session, hoặc dùng MODE = 'all'.")
 14 │
 15 │ for i in range(len(names)):
 16 │     for j in range(i + 1, len(names)):
 17 │         if names[i] not in RES and names[j] not in RES:
 18 │             continue
 19 │         a = RES.get(names[i], {'name': names[i]})
 20 │         b = RES.get(names[j], {'name': names[j]})
 21 │         a.setdefault('name', names[i])
 22 │         b.setdefault('name', names[j])
 23 │         oa, ob = SRC[names[i]], SRC[names[j]]
 24 │         md5_hit = int(len(set(oa.md5) & set(ob.md5)))
 25 │         dhash_hit = int(len(set(oa.dhash) & set(ob.dhash)))
 26 │         p = near_pairs(oa.dhash.values, ob.dhash.values)
 27 │         ma = len(set(p[:, 0])) if len(p) else 0
 28 │         mb = len(set(p[:, 1])) if len(p) else 0
 29 │
 30 │         print(f'\n--- {a["name"]} ({len(oa):,})  vs  {b["name"]} ({len(ob):,}) ---')
 31 │         print(f'Trùng MD5: {md5_hit} hash | trùng dhash khít: {dhash_hit} hash | '
 32 │               f'cặp gần trùng: {len(p):,}')
 33 │         print(f'→ {ma:,}/{len(oa):,} ({ma/len(oa)*100:.2f}%) ảnh bên {a["name"]} có ảnh giống bên kia')
 34 │         print(f'→ {mb:,}/{len(ob):,} ({mb/len(ob)*100:.2f}%) ảnh bên {b["name"]} có ảnh giống bên kia')
 35 │
 36 │         CROSS.append(dict(dataset_a=a['name'], dataset_b=b['name'],
 37 │                           n_a=len(oa), n_b=len(ob),
 38 │                           trung_md5=md5_hit, trung_dhash=dhash_hit,
 39 │                           cap_gan_trung=len(p),
 40 │                           anh_trung_a=ma, anh_trung_b=mb,
 41 │                           pct_a=round(ma / len(oa) * 100, 2),
 42 │                           pct_b=round(mb / len(ob) * 100, 2)))
 43 │
 44 │         if len(p):
 45 │             det = pd.DataFrame({
 46 │                 'dataset_a': a['name'], 'dataset_b': b['name'], 'dist': p[:, 2],
 47 │                 'file_a': oa.filename.values[p[:, 0]], 'label_a': oa.label.values[p[:, 0]],
 48 │                 'path_a': oa.path.values[p[:, 0]],
 49 │                 'file_b': ob.filename.values[p[:, 1]], 'label_b': ob.label.values[p[:, 1]],
 50 │                 'path_b': ob.path.values[p[:, 1]]})
 51 │             CROSS_DETAIL.append(det)
 52 │             print('Bảng chéo nhãn của các cặp trùng:')
 53 │             display(pd.crosstab(det.label_a, det.label_b))
 54 │
 55 │ CROSS = pd.DataFrame(CROSS)
 56 │ display(CROSS)
 57 │
 58 │ CD = pd.concat(CROSS_DETAIL).sort_values('dist').reset_index(drop=True) if CROSS_DETAIL \
 59 │      else pd.DataFrame(columns=['dataset_a', 'dataset_b', 'dist', 'label_a', 'label_b',
 60 │                                 'file_a', 'file_b', 'path_a', 'path_b'])
 61 │
 62 │ for r in RES.values():
 63 │     if len(CROSS):
 64 │         CROSS.to_csv(r['out'] / 'cross_dataset_overlap.csv', index=False)
 65 │     if len(CD):
 66 │         CD.to_csv(r['out'] / 'cross_dataset_pairs.csv', index=False)
 67 │
 68 │ if len(CD):
 69 │     show = CD[CD.path_a.apply(lambda x: Path(str(x)).exists())
 70 │               & CD.path_b.apply(lambda x: Path(str(x)).exists())].head(4)
 71 │ if len(CD) and len(show):
 72 │     fig, axes = plt.subplots(len(show), 2, figsize=(7, 3.4 * len(show)))
 73 │     axes = np.atleast_2d(axes)
 74 │     for r, (_, row) in enumerate(show.iterrows()):
 75 │         for c, (pth, tag) in enumerate([(row.path_a, f'{row.dataset_a} / {row.label_a}'),
 76 │                                         (row.path_b, f'{row.dataset_b} / {row.label_b}')]):
 77 │             with Image.open(pth) as im:
 78 │                 axes[r, c].imshow(im.convert('RGB'))
 79 │             axes[r, c].set_title(f'{tag}\nHamming = {row.dist}', fontsize=8)
 80 │             axes[r, c].axis('off')
 81 │     fig.suptitle('Các cặp ảnh giống nhau giữa 2 dataset khác nguồn', fontweight='bold')
 82 │     plt.tight_layout()
 83 │     for r in RES.values():
 84 │         fig.savefig(r['out'] / 'cross_dataset_samples.png', bbox_inches='tight')
 85 │     plt.show()
 86 │ else:
 87 │     print('\nKhông có cặp ảnh nào gần trùng giữa các dataset.')
```

</details>

<a id="o-16"></a>

### Ô 16 · Tổng hợp và vẽ biểu đồ so sánh

| Dòng | Giải thích |
|---:|---|
| 1–4 | cmp_row tạo một hàng cho một nguồn. Lấy bảng cặp nd và số ảnh hợp lệ n, đếm cạnh có nhãn khác chia tổng số cạnh thành phần trăm (0 khi không có), làm tròn một số lẻ. Lấy hàng đầu của bảng sep đã sắp score giảm. |
| 5–10 | Mở từ điển với tên, tổng file, số ảnh hợp lệ, số lớp và imbalance (hai số lẻ). “unique sau dedup” là số thành phần liên thông của dHash/Pillow; “dư thừa %”=100×(1−số cụm/n). Cột cuối lấy tỷ lệ khác nhãn ở dòng 3. |
| 11–16 | Ghi tên và điểm của đặc trưng đứng đầu (hai số lẻ), nhận định có chia sẵn khi gặp hơn một giá trị split, số nhóm MD5 xuyên split, độ phân giải có tần suất cao nhất ghép từ cặp index (rộng,cao). Trả hàng đã đủ cột. |
| 18–22 | Lập DataFrame từ các nguồn trong RES, hiển thị và ghi so_sanh_dataset.csv ở thư mục làm việc. Lặp qua từng nguồn để ghi bản sao dataset_comparison.csv trong thư mục riêng. |
| 24–27 | Mở hình 1×3 khổ 17×4,5 và đặt x là dãy vị trí nguồn. Vẽ cột “hợp lệ” dịch −0,2 và cột “số cụm” dịch +0,2, cùng bề rộng 0,4 để so kề nhau. |
| 28–31 | Cố định các vạch ở x, gắn tên nguồn xoay 15° cỡ 8, đặt tiêu đề quy mô và chú giải. |
| 33–35 | Vẽ phần trăm dư thừa mỗi nguồn bằng cột cam. Lần qua các cột để ghi giá trị % ngay phía trên. |
| 36–38 | Đặt vị trí và tên nguồn xoay 15° cho trục giữa, ghi tiêu đề tỷ lệ dư thừa nội bộ. |
| 40–44 | Khi có kết quả so chéo, viết tên hai nguồn thành nhãn ba dòng. Lấy số lớn hơn giữa pct_a và pct_b của TỪNG hàng (axis=1) để vẽ, rồi gắn chính giá trị % này ở đầu cột. |
| 45–49 | Đặt vạch cho từng cặp nguồn, dán nhãn cỡ 7 và tiêu đề mô tả phép max. Nếu bảng so chéo trống, ghi thông báo một nguồn trên trục phải. |
| 51–54 | Dàn lại bố cục, lưu dataset_comparison.png vào từng thư mục nguồn rồi hiển thị hình chung. |

<details>
<summary>Xem 54 dòng mã gốc của ô 16</summary>

```text
  1 │ def cmp_row(r):
  2 │     nd, n = r['nd'], len(r['ok'])
  3 │     xlab = round((~nd.same_label).sum() / len(nd) * 100, 1) if len(nd) else 0.0
  4 │     best = r['sep'].iloc[0]
  5 │     return {
  6 │         'dataset': r['name'], 'tổng ảnh': len(r['df']), 'hợp lệ': n,
  7 │         'số lớp': len(r['labels']), 'imbalance': round(r['imbalance'], 2),
  8 │         'unique sau dedup': r['n_visual_unique'],
  9 │         'dư thừa %': round((1 - r['n_visual_unique'] / n) * 100, 1),
 10 │         'cặp gần trùng khác nhãn %': xlab,
 11 │         'đặc trưng tách lớp tốt nhất': best.feature,
 12 │         'điểm tách lớp': round(best.score, 2),
 13 │         'có split sẵn': 'có' if r['df'].split.nunique() > 1 else 'không',
 14 │         'leakage split': r['leak_groups'],
 15 │         'kích thước phổ biến': f"{int(r['top_res'].index[0][0])}x{int(r['top_res'].index[0][1])}",
 16 │     }
 17 │
 18 │ cmp = pd.DataFrame([cmp_row(r) for r in RES.values()])
 19 │ display(cmp)
 20 │ cmp.to_csv(WORK_DIR / 'so_sanh_dataset.csv', index=False)
 21 │ for r in RES.values():
 22 │     cmp.to_csv(r['out'] / 'dataset_comparison.csv', index=False)
 23 │
 24 │ fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
 25 │ x = np.arange(len(cmp))
 26 │ axes[0].bar(x - .2, cmp['hợp lệ'], .4, label='ảnh hợp lệ', color='#bbbbbb')
 27 │ axes[0].bar(x + .2, cmp['unique sau dedup'], .4, label='sau khi dedup', color='#66c2a5')
 28 │ axes[0].set_xticks(x)
 29 │ axes[0].set_xticklabels(cmp.dataset, rotation=15, fontsize=8)
 30 │ axes[0].set_title('Quy mô trước / sau khi loại trùng')
 31 │ axes[0].legend(fontsize=8)
 32 │
 33 │ axes[1].bar(x, cmp['dư thừa %'], color='#fc8d62')
 34 │ for i, v in enumerate(cmp['dư thừa %']):
 35 │     axes[1].text(i, v, f'{v}%', ha='center', va='bottom', fontsize=9)
 36 │ axes[1].set_xticks(x)
 37 │ axes[1].set_xticklabels(cmp.dataset, rotation=15, fontsize=8)
 38 │ axes[1].set_title('Tỷ lệ ảnh dư thừa trong nội bộ')
 39 │
 40 │ if len(CROSS):
 41 │     lbl = [f'{r.dataset_a}\nvs\n{r.dataset_b}' for _, r in CROSS.iterrows()]
 42 │     axes[2].bar(range(len(CROSS)), CROSS[['pct_a', 'pct_b']].max(axis=1), color='#e78ac3')
 43 │     for i, v in enumerate(CROSS[['pct_a', 'pct_b']].max(axis=1)):
 44 │         axes[2].text(i, v, f'{v}%', ha='center', va='bottom', fontsize=9)
 45 │     axes[2].set_xticks(range(len(CROSS)))
 46 │     axes[2].set_xticklabels(lbl, fontsize=7)
 47 │     axes[2].set_title('Mức trùng chéo cao nhất giữa từng cặp')
 48 │ else:
 49 │     axes[2].text(.5, .5, 'Chỉ có 1 dataset', ha='center', va='center')
 50 │
 51 │ plt.tight_layout()
 52 │ for r in RES.values():
 53 │     fig.savefig(r['out'] / 'dataset_comparison.png', bbox_inches='tight')
 54 │ plt.show()
```

</details>

<a id="o-18"></a>

### Ô 18 · Sinh báo cáo văn bản từng nguồn

| Dòng | Giải thích |
|---:|---|
| 1–4 | build_report lấy kết quả một nguồn r cùng bảng so chéo, mở các trường cần dùng vào biến cục bộ. name/df/ok là định danh/toàn bộ/hợp lệ; LABELS, totals, ct, sep, nd là nhãn, số file, bảng split, bảng xếp hạng, danh sách cạnh gần. n là số hàng ok. |
| 6–7 | pc định dạng 100×x/total với một số lẻ và dấu %. Nếu total bằng 0 thì trả dấu gạch để tránh lỗi chia. |
| 9–11 | L tạo danh sách dòng văn bản. A ban đầu là None, sau đó trỏ đến L.append để mỗi lần gọi A là thêm một dòng. Thêm tiêu đề báo cáo. |
| 12–17 | Ghi tên và đường dẫn. Nếu có các từ khóa exclude, nối chúng bằng dấu phẩy và ghi vào báo cáo. Ghi thời điểm máy chạy theo năm-tháng-ngày giờ:phút rồi thêm một dòng trống. |
| 19–23 | Mở phần tổng quan, ghi số file df, số hợp lệ và tỷ lệ so với df. Nếu còn file không hợp lệ thì ghép thêm số lỗi, rồi ghi tổng số lớp và tên từng lớp. |
| 24–30 | Nếu có nhiều subset, ghi số nhóm và số file từng nhóm. Đổi sublabel rỗng thành NaN để kiểm tra có nhãn con thực hay không; nếu có thì lọc, đếm các chuỗi nhãn con và liệt kê số file cho từng giá trị. |
| 31–35 | Mỗi hậu tố được tính phần trăm trên toàn bộ df. Mỗi mode Pillow tính trên ảnh hợp lệ n. Ghi từng dòng tương ứng rồi ngắt đoạn. |
| 37–41 | Thêm tiêu đề cân bằng, một hàng đếm và tỷ trọng cho mỗi lớp. Ghi imbalance hai số lẻ và tên lớp đông nhất/ít nhất bằng idxmax/idxmin. |
| 42–46 | Dựng câu nhận định bằng các ngưỡng tác giả đặt. Tỷ số <1,2 được gọi là ít mất cân bằng; từ 1,2 tới <1,5 là nhẹ; từ 1,5 tới <3 được gợi ý trọng số hoặc lấy mẫu thêm; từ 3 trở lên gợi ý cân bằng. Thêm dòng trống. Đây là câu văn tự sinh, chưa có thử nghiệm tác động class_weight ở ô này. |
| 48–52 | Mở phần split. Khi có ít nhất hai split, lặp qua số file mỗi split. Lọc bảng ct chỉ lấy các lớp có số file >0, ghép “nhãn số lượng”, ghi tổng và tỷ trọng của từng split trên toàn bộ file. |
| 53–58 | Ghi số nhóm MD5 đi qua nhiều split và mô tả có/không phát hiện rò rỉ theo MD5. Với chỉ một giá trị split, ghi hướng dẫn tự chia có phân tầng theo nhãn sau lọc. Dòng trống kết thúc phần này. Một giá trị train duy nhất cũng đi vào nhánh thứ hai. |
| 60–66 | Ghi nhóm MD5 lặp và số file tham gia, số MD5 phân biệt trên n, số dHash khít khác nhau, số cặp Hamming ≤6. Cuối cùng ghi số thành phần liên thông trên n. Khái niệm “ảnh thực sự khác nhau” trong mẫu câu chỉ có căn cứ là quy tắc đồ thị ở ô 9. |
| 67–71 | Tính phần dư bằng 1−số cụm/n. In phần trăm và phân loại dưới 2%, từ 2% tới dưới 10%, hoặc từ 10% trở lên. Ba mức “không đáng kể/chấp nhận/cao” là diễn giải được lập trình sẵn. |
| 72–77 | Nếu có cạnh, đếm số cạnh có hai nhãn khác nhau, thêm lời nhắc soát nhãn khi số này dương. Ghi riêng số nhóm MD5 mang nhiều nhãn và thêm dòng trống. |
| 79–83 | Mở phần so chéo, lọc các hàng có tên nguồn ở bất kỳ phía nào nếu bảng cross có dữ liệu. Khi có hàng liên quan, bắt đầu worst=0 và duyệt từng hàng. |
| 84–88 | Theo vị trí nguồn đang xét ở phía A hay B, tra tên và quy mô của nguồn kia; chọn số ảnh có cạnh và tỷ lệ thuộc chính nguồn đang viết báo cáo. Cập nhật tỷ lệ lớn nhất đối với nguồn này. |
| 89–92 | Cho từng đối tác, ghi quy mô đối tác, số hash khít chung và số cạnh gần, rồi số ảnh bên mình có ít nhất một cạnh cùng mẫu số và tỷ lệ. Sau vòng lặp in tỷ lệ lớn nhất. |
| 93–99 | Sinh nhận định theo worst <1%, <10%, <30%, hoặc còn lại. Các câu “độc lập”, “gần như cùng nguồn” là suy diễn cài sẵn từ ngưỡng; muốn xác minh nguồn gốc phải xem file/dữ liệu gốc. Nếu không có hàng so chéo thì ghi lý do, sau đó ngắt đoạn. |
| 101–105 | Mở phần kích thước; ghi min/max/mean/median của chiều rộng, rồi của chiều cao trên ok. top là bảng đếm các cặp kích thước, len(top) bằng số kiểu độ phân giải. |
| 106–109 | Đọc kích thước đứng đầu, số ảnh và tỷ lệ trên n. Nếu kích thước này chiếm >90% thì in nhận xét gần đồng nhất, còn lại in gợi ý resize 224×224 hoặc 256×256. Không thực hiện resize tập đầu vào ở dòng này. |
| 110–115 | Ghi trung bình và khoảng của tỷ số rộng/cao. Nếu trung bình cách 1 dưới 0,15 thì sinh lời nhận xét gần vuông, nếu không thì gợi ý đệm viền. Trung bình có thể che khuất ảnh rất dọc/ngang. Ghi mean/median/min/max của dung lượng chia 1.024, sau đó ngắt đoạn. |
| 117–122 | Mở phần màu theo lớp. Với từng nhãn, lấy hàng ok đúng nhãn, bỏ qua lớp rỗng, thêm tên lớp và số ảnh. |
| 123–128 | Ghi trung bình brightness và độ lệch chuẩn của brightness giữa các ảnh, cùng trung bình contrast/saturation. Ghi trung bình R, G, B rồi phần trăm pixel vàng, xanh, nâu trung bình của ảnh mỗi lớp, kết thúc phần bằng dòng trống. |
| 130–136 | Lặp qua tối đa năm đặc trưng xếp cao nhất. Ghi tên, score, lớp có trung bình thấp/cao nhất và giá trị tương ứng. Dùng đặc trưng đứng đầu cho câu gợi ý thử thủ công hoặc CNN, rồi ngắt đoạn. Bảng không hề huấn luyện hai mô hình để kiểm định gợi ý đó. |
| 138–140 | Thêm phần gợi ý, ghi số cụm và số lớp. Tính ảnh/lớp xấp xỉ bằng chia nguyên số cụm cho số lớp (mẫu số tối thiểu 1), không đếm số cụm thật ở từng lớp. |
| 141–145 | Chọn một câu gợi ý mô hình dựa trên số cụm <2.000, từ 2.000 tới <10.000, hoặc từ 10.000. Đây là các mốc tác giả đặt cho văn bản, không phải độ lớn tối thiểu của CNN. |
| 146–151 | Khi dư thừa ≥10% thì thêm lời nhắc dedup, có nhóm MD5 xuyên split thì khuyên chia lại, imbalance ≥1,5 thì khuyên trọng số balanced hoặc oversampling. Các điều kiện chỉ thêm chữ. |
| 152–157 | Nếu mode gồm RGBA thì khuyên đổi RGB. Nếu có nhiều mode thì liệt kê và nhắc chuẩn hóa. Khi có so chéo và giá trị cao nhất hai phía của các hàng liên quan đạt ≥10%, thêm lời nhắc về dedup giữa nguồn. |
| 158–165 | Thêm dòng trống, đường kẻ, tên thư mục đầu ra, danh sách tên mục hiện có đã sắp xếp, rồi đường kẻ cuối. join nối từng phần tử L bằng xuống dòng và trả chuỗi. Danh mục là tại thời điểm gọi hàm. |
| 167–172 | Với mỗi nguồn trong RES, gọi build_report cùng CROSS, ghép đường dẫn <nguồn>_eda_report.txt, ghi UTF-8, in tên file giữa các đường phân cách rồi in toàn văn. |

<details>
<summary>Xem 172 dòng mã gốc của ô 18</summary>

```text
  1 │ def build_report(r, cross):
  2 │     name, df, ok = r['name'], r['df'], r['ok']
  3 │     LABELS, totals, ct, sep, nd = r['labels'], r['totals'], r['ct'], r['sep'], r['nd']
  4 │     n = len(ok)
  5 │
  6 │     def pc(x, total):
  7 │         return f'{x/total*100:.1f}%' if total else '-'
  8 │
  9 │     L, A = [], None
 10 │     A = L.append
 11 │     A('Báo cáo EDA dataset – phân loại độ chín của chuối')
 12 │     A(f'Dataset : {name}')
 13 │     A(f'Đường dẫn: {r["root"]}')
 14 │     if r['exclude']:
 15 │         A(f'Đã loại khỏi phân tích: {", ".join(r["exclude"])}')
 16 │     A(f'Thời điểm: {datetime.now():%Y-%m-%d %H:%M}')
 17 │     A('')
 18 │
 19 │     A('TỔNG QUAN DATASET')
 20 │     A(f'- Tổng số file ảnh: {len(df):,}')
 21 │     A(f'- Ảnh hợp lệ: {n:,} ({pc(n, len(df))})' +
 22 │       ('' if n == len(df) else f' – {len(df)-n:,} file lỗi/không đọc được'))
 23 │     A(f'- Số lớp: {len(LABELS)} ({", ".join(map(str, LABELS))})')
 24 │     if df.subset.nunique() > 1:
 25 │         A(f'- Dataset có {df.subset.nunique()} nhóm con: ' +
 26 │           ', '.join(f'{k} {v:,}' for k, v in df.subset.value_counts().items()))
 27 │     if df.sublabel.replace('', np.nan).notna().any():
 28 │         sl = df.loc[df.sublabel != '', 'sublabel'].value_counts()
 29 │         A(f'- Trong mỗi lớp còn chia tiếp {len(sl)} mức: ' +
 30 │           ', '.join(f'{k} {v:,}' for k, v in sl.items()))
 31 │     for e, c in df.ext.value_counts().items():
 32 │         A(f'- Định dạng {e}: {c:,} ({pc(c, len(df))})')
 33 │     for m, c in ok['mode'].value_counts().items():
 34 │         A(f'- Color mode {m}: {c:,} ({pc(c, n)})')
 35 │     A('')
 36 │
 37 │     A('PHÂN BỐ LỚP & CÂN BẰNG')
 38 │     for l, c in totals.items():
 39 │         A(f'- {l}: {c:,} ảnh ({pc(c, len(df))})')
 40 │     A(f'- Tỷ lệ mất cân bằng: {r["imbalance"]:.2f}x '
 41 │       f'({totals.idxmax()} nhiều nhất, {totals.idxmin()} ít nhất)')
 42 │     A('- Mức mất cân bằng ' + ('KHÔNG đáng kể' if r['imbalance'] < 1.2 else
 43 │                                'NHẸ, chấp nhận được nhưng nên dùng class_weight' if r['imbalance'] < 1.5 else
 44 │                                'ĐÁNG KỂ, nên dùng class_weight hoặc oversampling' if r['imbalance'] < 3 else
 45 │                                'NẶNG, cần cân bằng lại dữ liệu trước khi train'))
 46 │     A('')
 47 │
 48 │     A('PHÂN BỐ SPLIT')
 49 │     if df.split.nunique() > 1:
 50 │         for sp, c in df.split.value_counts().items():
 51 │             detail = ' / '.join(f'{l} {v:,}' for l, v in ct.loc[sp][ct.loc[sp] > 0].items())
 52 │             A(f'- {sp}: {c:,} ảnh ({pc(c, len(df))}) – {detail}')
 53 │         A(f'- Số nhóm MD5 xuất hiện ở nhiều split: {r["leak_groups"]}' +
 54 │           (' – có DATA LEAKAGE giữa các split' if r['leak_groups'] else ' – không có leakage theo MD5'))
 55 │     else:
 56 │         A('- Dataset chưa chia sẵn train/test, ảnh nằm chung theo lớp')
 57 │         A('- Cần tự chia train/val/test (stratified theo nhãn) sau khi đã loại ảnh trùng')
 58 │     A('')
 59 │
 60 │     A('TRÙNG LẶP TRONG DATASET')
 61 │     A(f'- Trùng từng byte (MD5): {r["n_md5_dup_groups"]} nhóm / {len(r["dups"]):,} file')
 62 │     A(f'- Số ảnh unique theo MD5: {r["n_unique_md5"]:,}/{n:,} ({pc(r["n_unique_md5"], n)})')
 63 │     A(f'- Số ảnh khác nhau theo dhash: {r["n_unique_dhash"]:,} (bắt cả ảnh đã resize/nén lại)')
 64 │     A(f'- Cặp gần trùng Hamming ≤ {NEAR_DUP_THR}: {len(nd):,}')
 65 │     A(f'- Sau khi gộp cụm gần trùng còn {r["n_visual_unique"]:,} ảnh thực sự khác nhau '
 66 │       f'({pc(r["n_visual_unique"], n)})')
 67 │     dup_rate = 1 - r['n_visual_unique'] / n
 68 │     A(f'- Tỷ lệ dư thừa tổng thể: {dup_rate*100:.1f}%' +
 69 │       (' – không đáng kể' if dup_rate < .02 else
 70 │        ' – ở mức chấp nhận được, nên lọc trước khi train' if dup_rate < .10 else
 71 │        ' – CAO, bắt buộc deduplicate trước khi chia tập'))
 72 │     if len(nd):
 73 │         n_conf = int((~nd.same_label).sum())
 74 │         A(f'- Cặp gần trùng nhưng gán KHÁC NHÃN: {n_conf:,}' +
 75 │           (' – cần soát lại nhãn ở các cặp này' if n_conf else ''))
 76 │     A(f'- Nhóm MD5 bị gán nhiều nhãn khác nhau: {r["conflict_groups"]}')
 77 │     A('')
 78 │
 79 │     A('TRÙNG LẶP VỚI CÁC DATASET KHÁC')
 80 │     mine = cross[(cross.dataset_a == name) | (cross.dataset_b == name)] if len(cross) else cross
 81 │     if len(mine):
 82 │         worst = 0
 83 │         for _, c in mine.iterrows():
 84 │             other = c.dataset_b if c.dataset_a == name else c.dataset_a
 85 │             n_other = c.n_b if c.dataset_a == name else c.n_a
 86 │             hit = c.anh_trung_a if c.dataset_a == name else c.anh_trung_b
 87 │             pct = c.pct_a if c.dataset_a == name else c.pct_b
 88 │             worst = max(worst, pct)
 89 │             A(f'- vs {other} ({n_other:,} ảnh): trùng MD5 {c.trung_md5} hash, '
 90 │               f'trùng dhash {c.trung_dhash} hash, {c.cap_gan_trung:,} cặp gần trùng')
 91 │             A(f'  → {hit:,}/{n:,} ảnh ({pct}%) của {name} có ảnh giống bên {other}')
 92 │         A(f'- Mức trùng cao nhất với một dataset khác: {worst}%')
 93 │         A('- Đánh giá: ' + ('các dataset gần như độc lập, gộp lại được mà không sợ lặp dữ liệu' if worst < 1 else
 94 │                             'trùng ít, gộp được nhưng nên dedup theo dhash sau khi gộp' if worst < 10 else
 95 │                             'TRÙNG NHIỀU, nếu gộp sẽ có nhiều ảnh lặp – nên chọn 1 dataset làm chính hoặc dedup kỹ' if worst < 30 else
 96 │                             'TRÙNG RẤT NHIỀU, hai dataset gần như cùng một nguồn ảnh'))
 97 │     else:
 98 │         A('- Không có dataset nào khác trong lần chạy này để đối chiếu')
 99 │     A('')
100 │
101 │     A('KÍCH THƯỚC ẢNH')
102 │     A(f'- Width:  min {ok.w.min():.0f} – max {ok.w.max():.0f} – mean {ok.w.mean():.0f} – median {ok.w.median():.0f}')
103 │     A(f'- Height: min {ok.h.min():.0f} – max {ok.h.max():.0f} – mean {ok.h.mean():.0f} – median {ok.h.median():.0f}')
104 │     top = r['top_res']
105 │     A(f'- Số kích thước khác nhau: {len(top):,}')
106 │     A(f'- Kích thước phổ biến nhất: {int(top.index[0][0])}×{int(top.index[0][1])} '
107 │       f'({top.iloc[0]:,} ảnh, {pc(top.iloc[0], n)})')
108 │     A('- ' + ('Kích thước gần như ĐỒNG NHẤT, resize sẽ ít ảnh hưởng' if top.iloc[0] / n > .9 else
109 │              'Kích thước KHÔNG đồng nhất → cần resize thống nhất (224×224 hoặc 256×256)'))
110 │     A(f'- Aspect ratio: mean {ok.ratio.mean():.2f}, phạm vi {ok.ratio.min():.2f} – {ok.ratio.max():.2f}')
111 │     A('- ' + ('Phần lớn ảnh gần vuông → resize vuông ít biến dạng' if abs(ok.ratio.mean() - 1) < .15 else
112 │              'Ảnh lệch khỏi hình vuông → cân nhắc pad thay vì resize thẳng'))
113 │     A(f'- Dung lượng: mean {ok.size_kb.mean():.0f} KB, median {ok.size_kb.median():.0f} KB, '
114 │       f'phạm vi {ok.size_kb.min():.0f} – {ok.size_kb.max():.0f} KB')
115 │     A('')
116 │
117 │     A('ĐẶC TRƯNG PIXEL & MÀU SẮC THEO LỚP')
118 │     for l in LABELS:
119 │         g = ok[ok.label == l]
120 │         if not len(g):
121 │             continue
122 │         A(f'- {l} ({len(g):,} ảnh):')
123 │         A(f'    brightness {g.brightness.mean():.3f} ± {g.brightness.std():.3f} | '
124 │           f'contrast {g.contrast.mean():.3f} | saturation {g.saturation.mean():.3f}')
125 │         A(f'    RGB = {g.R.mean():.3f} / {g.G.mean():.3f} / {g.B.mean():.3f}')
126 │         A(f'    pixel vàng {g.yellow_frac.mean()*100:.1f}% | xanh {g.green_frac.mean()*100:.1f}% | '
127 │           f'nâu {g.brown_frac.mean()*100:.1f}%')
128 │     A('')
129 │
130 │     A('ĐẶC TRƯNG PHÂN BIỆT LỚP TỐT NHẤT')
131 │     for _, s in sep.head(5).iterrows():
132 │         A(f'- {s.feature}: score {s.score:.2f} (thấp nhất ở {s.lo_class} = {s.lo:.3f}, '
133 │           f'cao nhất ở {s.hi_class} = {s.hi:.3f})')
134 │     A(f'- Rõ nhất là {sep.iloc[0].feature}; nếu các đặc trưng màu tách được lớp thì feature thủ công '
135 │       'còn dùng được, nếu score đều thấp thì nên đi thẳng CNN/transfer learning')
136 │     A('')
137 │
138 │     A('NHẬN XÉT CHUNG VÀ GỢI Ý')
139 │     A(f'- Quy mô sau khi loại trùng: {r["n_visual_unique"]:,} ảnh cho {len(LABELS)} lớp '
140 │       f'(~{r["n_visual_unique"]//max(len(LABELS),1):,} ảnh/lớp)')
141 │     A('- ' + ('Số lượng khá ít, nên dùng transfer learning + augmentation mạnh'
142 │              if r['n_visual_unique'] < 2000 else
143 │              'Quy mô vừa, đủ cho fine-tuning CNN pre-trained'
144 │              if r['n_visual_unique'] < 10000 else
145 │              'Quy mô lớn, có thể train from scratch hoặc fine-tune thoải mái'))
146 │     if dup_rate >= .10:
147 │         A('- Việc đầu tiên: deduplicate theo dhash rồi mới chia train/val/test')
148 │     if r['leak_groups']:
149 │         A('- Split sẵn có bị leakage → chia lại từ tập đã dedup, stratified theo nhãn')
150 │     if r['imbalance'] >= 1.5:
151 │         A("- Mất cân bằng lớp → class_weight='balanced' hoặc oversampling lớp ít")
152 │     if 'RGBA' in set(ok['mode']):
153 │         A('- Có ảnh RGBA → convert sang RGB trước khi train')
154 │     if ok['mode'].nunique() > 1:
155 │         A(f'- Color mode không thống nhất ({", ".join(map(str, ok["mode"].unique()))}) → ép convert RGB')
156 │     if len(mine) and max(mine.pct_a.max(), mine.pct_b.max()) >= 10:
157 │         A('- Trùng nhiều với dataset khác → nếu gộp nhiều nguồn phải dedup chéo trước khi chia tập')
158 │     A('')
159 │
160 │     A('=' * 80)
161 │     A(f'  Thư mục kết quả: {r["out"]}')
162 │     for f in sorted(r['out'].iterdir()):
163 │         A(f'  - {f.name}')
164 │     A('=' * 80)
165 │     return '\n'.join(L)
166 │
167 │ for r in RES.values():
168 │     txt = build_report(r, CROSS)
169 │     path = r['out'] / f'{r["name"]}_eda_report.txt'
170 │     path.write_text(txt, encoding='utf-8')
171 │     print(f'\n\n{"#"*90}\n# {path}\n{"#"*90}')
172 │     print(txt)
```

</details>

<a id="o-20"></a>

### Ô 20 · Sinh báo cáo tổng hợp

| Dòng | Giải thích |
|---:|---|
| 1–5 | Khởi tạo L rỗng, biến A tạm bằng None rồi gán L.append. Thêm tiêu đề bảng tổng hợp, thời điểm hiện tại của máy và MODE, rồi dòng trống. |
| 6–7 | Chuyển cmp thành bảng chữ không in index pandas, thêm vào danh sách dòng và ngắt đoạn. |
| 9–14 | Mở phần chi tiết, duyệt các nguồn trong RES. n nhận số ảnh hợp lệ nhưng không được dùng tiếp trong ô này. In tên nguồn trong ngoặc vuông, đường dẫn vào và danh sách lớp. |
| 15–19 | Ghi “lớp số lượng” cho từng phần tử totals. Ghi số cụm dHash cũ và trung bình chia nguyên theo số lớp, lấy max(...,1) bảo vệ mẫu số. Lấy ba đặc trưng đầu từ sep kèm score hai số lẻ rồi ghi thành một dòng. |
| 20–25 | Duyệt nhãn, lọc ảnh hợp lệ từng nhãn. Khi có ảnh, ghi tỷ lệ vàng, xanh, nâu trung bình nhân 100 và căn ngay cột chữ/số. Sau mọi nguồn, ngắt đoạn. |
| 27–33 | Nếu có CROSS, duyệt từng cặp nguồn. Ghi số cạnh gần cùng số giá trị MD5/dHash khít, rồi số ảnh tham gia trên tổng ảnh và phần trăm riêng cho phía A và phía B. |
| 34–39 | Lấy tỷ lệ lớn nhất trên cả hai cột của mọi cặp nguồn, ghi mx. Chọn câu nhận xét cho <1%, 1% tới <10%, hoặc ≥10%. Một lần dò không phát hiện cạnh không kiểm định hai nguồn độc lập. |
| 40–42 | Khi CROSS trống thì ghi thông báo một nguồn, rồi thêm dòng ngắt. |
| 44–46 | Mở phần hướng dẫn đọc. Hai câu mẫu diễn giải số cụm và tỷ lệ khác nhãn; nên đọc chúng cùng giới hạn của hash. Cặp gần khác nhãn có thể do nền/đường biên giống hoặc nhãn sai, nên tỷ lệ này không đo trực tiếp hiệu quả đặc trưng màu. |
| 47–51 | Thêm lời nhắc xem cột split và số nhóm MD5 xuyên split, ngưỡng imbalance 1,5/3 và hình mẫu để soát nhãn. Đây là văn bản báo cáo, không đổi split, trọng số hay chọn nguồn tự động. |
| 52–58 | Thêm dòng trống và đường phân cách 80 dấu bằng, nối L bằng xuống dòng. Ghi UTF-8 vào so_sanh_dataset.txt ở WORK_DIR, in nội dung và vị trí đã lưu. |

<details>
<summary>Xem 58 dòng mã gốc của ô 20</summary>

```text
  1 │ L, A = [], None
  2 │ A = L.append
  3 │ A('BẢNG SO SÁNH CÁC DATASET – phân loại độ chín của chuối')
  4 │ A(f'Thời điểm: {datetime.now():%Y-%m-%d %H:%M}   |   MODE = {MODE}')
  5 │ A('')
  6 │ A(cmp.to_string(index=False))
  7 │ A('')
  8 │
  9 │ A('CHI TIẾT TỪNG DATASET')
 10 │ for r in RES.values():
 11 │     n = len(r['ok'])
 12 │     A(f'\n[{r["name"]}]')
 13 │     A(f'  đường dẫn   : {r["root"]}')
 14 │     A(f'  lớp         : {", ".join(map(str, r["labels"]))}')
 15 │     A(f'  phân bố     : ' + ', '.join(f'{l} {c:,}' for l, c in r['totals'].items()))
 16 │     A(f'  dùng được   : {r["n_visual_unique"]:,} ảnh khác nhau '
 17 │       f'(~{r["n_visual_unique"]//max(len(r["labels"]),1):,}/lớp)')
 18 │     top3 = ', '.join(f'{s.feature} {s.score:.2f}' for _, s in r['sep'].head(3).iterrows())
 19 │     A(f'  tách lớp    : {top3}')
 20 │     for l in r['labels']:
 21 │         g = r['ok'][r['ok'].label == l]
 22 │         if len(g):
 23 │             A(f'    {l:<14} vàng {g.yellow_frac.mean()*100:>5.1f}%  '
 24 │               f'xanh {g.green_frac.mean()*100:>5.1f}%  nâu {g.brown_frac.mean()*100:>5.1f}%')
 25 │ A('')
 26 │
 27 │ A('TRÙNG LẶP CHÉO GIỮA CÁC DATASET')
 28 │ if len(CROSS):
 29 │     for _, c in CROSS.iterrows():
 30 │         A(f'- {c.dataset_a} vs {c.dataset_b}: {c.cap_gan_trung:,} cặp gần trùng '
 31 │           f'(MD5 {c.trung_md5}, dhash {c.trung_dhash})')
 32 │         A(f'    {c.anh_trung_a:,}/{c.n_a:,} ({c.pct_a}%) bên {c.dataset_a}  |  '
 33 │           f'{c.anh_trung_b:,}/{c.n_b:,} ({c.pct_b}%) bên {c.dataset_b}')
 34 │     mx = max(CROSS.pct_a.max(), CROSS.pct_b.max())
 35 │     A(f'- Mức trùng cao nhất giữa hai dataset bất kỳ: {mx}%')
 36 │     A('- ' + ('Các dataset độc lập nhau → dùng cái này train, cái kia test '
 37 │              'là một phép kiểm chứng sạch' if mx < 1 else
 38 │              'Trùng ít, gộp được nhưng phải dedup chéo trước khi chia tập' if mx < 10 else
 39 │              'Trùng nhiều, không nên gộp – chọn một cái làm chính'))
 40 │ else:
 41 │     A('- Chỉ có 1 dataset trong lần chạy này')
 42 │ A('')
 43 │
 44 │ A('ĐỌC BẢNG NÀY THẾ NÀO')
 45 │ A('- Cột "unique sau dedup" mới là lượng dữ liệu thật sự có, không phải cột "tổng ảnh".')
 46 │ A('- "cặp gần trùng khác nhãn %" cao → nhãn không bám theo màu, đặc trưng thủ công sẽ yếu.')
 47 │ A('- "có split sẵn = có" thì tái lập được kết quả với tác giả gốc, nhưng vẫn phải xem '
 48 │   'cột "leakage split" có bằng 0 không.')
 49 │ A('- Mất cân bằng từ 1.5x trở lên thì đặt class_weight; từ 3x trở lên nên cân bằng lại dữ liệu.')
 50 │ A('- Số liệu ở đây chỉ nói về dữ liệu. Trước khi chốt, mở samples_*.png của ứng viên '
 51 │   'dẫn đầu để xem nhãn có hợp lý không.')
 52 │ A('')
 53 │ A('=' * 80)
 54 │
 55 │ txt = '\n'.join(L)
 56 │ (WORK_DIR / 'so_sanh_dataset.txt').write_text(txt, encoding='utf-8')
 57 │ print(txt)
 58 │ print('\nĐã lưu:', WORK_DIR / 'so_sanh_dataset.txt')
```

</details>

<a id="o-22"></a>

### Ô 22 · Định nghĩa sáu hash và bảy phép biến đổi

| Dòng | Giải thích |
|---:|---|
| 3–4 | time đo thời gian tính hash, ThreadPoolExecutor cung cấp xử lý theo luồng; hai import lặp lại để phần thí nghiệm rõ phụ thuộc. |
| 6–9 | cv2 đọc và biến đổi ảnh bằng OpenCV, scipy.sparse chọn nửa trên của đồ thị, roc_auc_score chấm khả năng xếp hạng, radius_neighbors_graph tìm cặp trong bán kính Hamming. |
| 11–13 | Tạo và tái sử dụng thư mục hash_compare để ghi kết quả thí nghiệm. HC_SEED=42 cố định lựa chọn ngẫu nhiên khi dữ liệu và thứ tự được giữ. |
| 14–17 | Lấy tối đa 400 ảnh gốc, dự kiến 2.800 bản sao (7 phép/ảnh) và 20.000 cặp âm. So sánh hash tại recall mục tiêu 0,95. Bỏ phép kiểm tra toàn dữ liệu nếu ước lượng trên 30 triệu cặp để hạn chế RAM; đây là ngưỡng tài nguyên, không phải ngưỡng nhận dạng. |
| 19–21 | Ba bộ ba tên hash, ngưỡng bit và mô tả: dHash-64/6 (EDA cũ) và dHash-256/6, /16 (preprocessing cũ). Hai ngưỡng pHash hiện tại được khảo sát riêng ở ô 27–28. |
| 23 | Regex khớp toàn tên file không đuôi: nhóm 1 tên giống bằng chữ Latin, nhóm 2 nhãn, nhóm không lưu là top/bottom/left/right, nhóm 3 là số ID. IGNORECASE chấp nhận kiểu viết hoa khác nhau. Gộp nhiều góc của một quả dựa trên quy ước tên file này. |
| 26–29 | ahash nhận ảnh xám và cạnh n. Docstring mô tả phương pháp. Thu ảnh về n×n bằng INTER_AREA, đổi float32, so mỗi ô với trung bình của cả lưới và trải thành n² bit bool. Cùng độ sáng trung bình nhận bit 0 theo dấu >. |
| 32–35 | dhash thu ảnh xám về rộng n+1, cao n bằng INTER_AREA (thứ tự đối số OpenCV là rộng, cao). So từng ô từ cột thứ hai với láng giềng trái, trải n² bit. Hash mô tả chiều thay đổi độ sáng ngang; nền giống nhau có thể tạo hash gần. |
| 38–42 | phash thu về 4n×4n và float32 để thực hiện DCT (biến đổi cosin rời rạc). Cắt góc trên trái n×n, giữ các thành phần tần số thấp miêu tả biến đổi sáng tối quy mô lớn. So với trung vị của toàn khối kể cả hệ số DC ở [0,0], rồi trải thành bit. Đây là biến thể cụ thể trong repo. |
| 46–48 | Duyệt tích của ba hàm và n bằng 8 hoặc 16 để tạo HASHES tên 64/256 bit → (hàm,n). BITS lưu n² cho mỗi tên, dùng quy đổi ngưỡng bit ↔ tỷ lệ. |
| 51–52 | hash_all nhận một ảnh xám và trả từ điển sáu vector, dùng cùng ảnh cho mọi hàm. |
| 55–56 | read_bgr đọc toàn bộ byte từ đường dẫn bằng np.fromfile rồi giải mã uint8 bằng OpenCV ở chế độ màu BGR. imdecode có thể trả None. |
| 59–60 | to_gray dùng hằng COLOR_BGR2GRAY để tính ảnh xám từ thứ tự kênh OpenCV; khác phép trung bình cộng g ở ô 9. |
| 63–66 | jpeg nén mảng BGR thành bộ đệm JPEG với chất lượng được truyền, bỏ qua cờ thành công của imencode, rồi giải mã bộ đệm về BGR. Tác động là qua chu kỳ nén mất mát thật trong RAM. |
| 69–73 | crop lấy cao/rộng, nhân frac rồi cắt phần lẻ về int để tính số pixel bỏ mỗi cạnh. Lát cắt từ dy tới h−dy và dx tới w−dx giữ vùng giữa. |
| 76–77 | half bỏ kích thước tuyệt đối, truyền fx=fy=0,5 để giảm một nửa hai chiều. INTER_AREA dùng đóng góp diện tích pixel khi thu nhỏ. |
| 82–84 | Mở ánh xạ tên phép thành hàm. Phép đầu thu nhỏ một nửa, phép thứ hai gọi chu trình JPEG với quality 60. |
| 85–86 | Tăng sáng dùng alpha=1,beta=30; giảm tương phản dùng alpha=0,8,beta=25. convertScaleAbs lấy giá trị tuyệt đối rồi ép bão hòa về 8 bit; thêm 25 giữ mức giữa gần vị trí cũ. |
| 87–90 | GaussianBlur cửa sổ 5×5 với sigmaX=0 để OpenCV suy sigma; crop bỏ 5% mỗi cạnh; phép cuối giảm hai chiều một nửa rồi nén JPEG quality 60. Mỗi phép tạo bản sao dương từ cùng ảnh gốc. |
| 91–92 | In tên sáu hash và danh sách phép tạo bản sao để kiểm tra đúng cấu hình trước khi chạy. |

<details>
<summary>Xem 92 dòng mã gốc của ô 22</summary>

```text
  1 │ # Tham số và 6 hàm hash cần so: aHash / dHash / pHash, mỗi loại 64 bit (lưới 8) và 256 bit (lưới 16).
  2 │ # Mọi hash tính trên ảnh xám đọc bằng OpenCV, giống hệt cách preprocessing đọc ảnh.
  3 │ import time
  4 │ from concurrent.futures import ThreadPoolExecutor
  5 │
  6 │ import cv2
  7 │ from scipy import sparse
  8 │ from sklearn.metrics import roc_auc_score
  9 │ from sklearn.neighbors import radius_neighbors_graph
 10 │
 11 │ HC_DIR = WORK_DIR / 'hash_compare'          # nơi lưu bảng và hình của mục này
 12 │ HC_DIR.mkdir(parents=True, exist_ok=True)
 13 │ HC_SEED = 42
 14 │ N_ORIG = 400              # số ảnh gốc dùng để tạo bản sao tổng hợp (mỗi ảnh x 7 phép biến đổi)
 15 │ N_NEG = 20_000            # số cặp ảnh KHÁC nhau (cùng dataset, cùng nhãn, khác MD5, khác quả)
 16 │ TARGET_RECALL = 0.95      # so các hash ở cùng mức: ngưỡng bắt được 95% bản sao
 17 │ MAX_REAL_PAIRS = 3e7      # ước tính số cặp quá lớn thì bỏ phần đếm trên dữ liệu thật (tránh hết RAM)
 18 │ # quy tắc thật đang / đã dùng: (hash, ngưỡng bit, mô tả)
 19 │ RULES = [('dHash-64', 6, 'EDA cũ: dHash 64 bit, <= 6 bit'),
 20 │          ('dHash-256', 6, 'preprocessing: dHash 256 bit, <= 6 bit (DUP_THR, loại trùng)'),
 21 │          ('dHash-256', 16, 'preprocessing: dHash 256 bit, <= 16 bit (GROUP_THR, gom nhóm)')]
 22 │ # tên file BananaID: <Giống>_<Nhãn>_<Góc>_<ID> (giống preprocessing) -> 4 góc chụp của cùng 1 quả
 23 │ FRUIT_NAME = re.compile(r'^([A-Za-z]+)_(.+?)_(?:top|bottom|left|right)_(\d+)$', re.IGNORECASE)
 24 │
 25 │
 26 │ def ahash(gray, n):
 27 │     """aHash (average hash): thu về n x n, bit = pixel sáng hơn trung bình ảnh."""
 28 │     small = cv2.resize(gray, (n, n), interpolation=cv2.INTER_AREA).astype(np.float32)
 29 │     return (small > small.mean()).ravel()
 30 │
 31 │
 32 │ def dhash(gray, n):
 33 │     """dHash (difference hash): thu về n x (n+1), bit = pixel bên phải sáng hơn pixel bên trái (giống preprocessing)."""
 34 │     small = cv2.resize(gray, (n + 1, n), interpolation=cv2.INTER_AREA)
 35 │     return (small[:, 1:] > small[:, :-1]).ravel()
 36 │
 37 │
 38 │ def phash(gray, n):
 39 │     """pHash (perceptual hash): thu về 4n x 4n, DCT, giữ n x n tần số thấp, bit = hệ số lớn hơn trung vị."""
 40 │     small = cv2.resize(gray, (4 * n, 4 * n), interpolation=cv2.INTER_AREA).astype(np.float32)
 41 │     low = cv2.dct(small)[:n, :n]
 42 │     return (low > np.median(low)).ravel()
 43 │
 44 │
 45 │ # 'aHash-64', 'aHash-256', 'dHash-64', ... -> (hàm, cạnh lưới n); số bit = n x n
 46 │ HASHES = {f'{name}-{n * n}': (fn, n) for name, fn in [('aHash', ahash), ('dHash', dhash), ('pHash', phash)]
 47 │           for n in (8, 16)}
 48 │ BITS = {k: n * n for k, (_, n) in HASHES.items()}
 49 │
 50 │
 51 │ def hash_all(gray):
 52 │     return {k: fn(gray, n) for k, (fn, n) in HASHES.items()}
 53 │
 54 │
 55 │ def read_bgr(path):
 56 │     return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
 57 │
 58 │
 59 │ def to_gray(bgr):
 60 │     return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
 61 │
 62 │
 63 │ def jpeg(bgr, quality):
 64 │     """Nén lại JPEG rồi giải nén, như ảnh bị lưu lại / tải lên mạng."""
 65 │     _, buf = cv2.imencode('.jpg', bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
 66 │     return cv2.imdecode(buf, cv2.IMREAD_COLOR)
 67 │
 68 │
 69 │ def crop(bgr, frac):
 70 │     """Cắt bỏ frac mỗi cạnh."""
 71 │     h, w = bgr.shape[:2]
 72 │     dy, dx = int(h * frac), int(w * frac)
 73 │     return bgr[dy:h - dy, dx:w - dx]
 74 │
 75 │
 76 │ def half(bgr):
 77 │     return cv2.resize(bgr, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
 78 │
 79 │
 80 │ # Các cách 1 ảnh bị "nhân bản" trong dataset thật: resize, nén lại, chỉnh sáng / tương phản, mờ, cắt viền.
 81 │ # Bản sao tạo ra là TRÙNG THẬT (biết chắc), nên dùng làm đáp án để đo hash bắt được bao nhiêu.
 82 │ TRANSFORMS = {
 83 │     'thu nhỏ 50%': half,
 84 │     'nén JPEG q=60': lambda b: jpeg(b, 60),
 85 │     'sáng +30': lambda b: cv2.convertScaleAbs(b, alpha=1.0, beta=30),
 86 │     'tương phản x0.8': lambda b: cv2.convertScaleAbs(b, alpha=0.8, beta=25),
 87 │     'mờ Gauss 5x5': lambda b: cv2.GaussianBlur(b, (5, 5), 0),
 88 │     'cắt viền 5%': lambda b: crop(b, 0.05),
 89 │     'thu nhỏ 50% + JPEG q=60': lambda b: jpeg(half(b), 60),
 90 │ }
 91 │ print('Hash cần so:', ', '.join(HASHES))
 92 │ print('Phép biến đổi tạo bản sao:', ', '.join(TRANSFORMS))
```

</details>

<a id="o-23"></a>

### Ô 23 · Tạo cặp dương, cặp âm và đo tốc độ

| Dòng | Giải thích |
|---:|---|
| 7–9 | fruit_of chỉ áp regex cho BananaID trên stem của tên file. Nếu khớp, khóa quả ghép giống và nhãn chữ thường cùng số ID đã đổi int nên bỏ khác biệt số 0 đầu, dùng dấu thẳng phân trường. Góc chụp không nằm trong khóa. Tên khác quy ước hoặc nguồn khác trả None. |
| 12–14 | hash_file đọc BGR. Ảnh không giải mã được trả None, còn lại đổi xám rồi tính đủ sáu vector hash. |
| 17–19 | Mỗi nguồn RES lấy path, filename, label, md5 từ ok rồi thêm tên nguồn. Nối theo hàng với index liên tục thành ALL, bắt đầu đo thời gian. Cache của nguồn khác chỉ dùng ở ô 14, không được gộp vào thí nghiệm này. |
| 20–24 | Dùng tám luồng áp hash_file theo thứ tự ALL.path. Biến keep đánh dấu ảnh có kết quả. Lọc và đánh lại index của ALL, đồng thời bỏ các None trong danh sách hashes để vị trí hai cấu trúc còn tương ứng. |
| 25–27 | Ghép nguồn/tên để tạo cột fruit cho từng ảnh. Mỗi H[k] chồng các vector của cùng hash thành ma trận bool số ảnh × số bit. In số ảnh đã hash, số lỗi bị bỏ và tổng thời gian kể cả giải mã, khác thời gian chỉ hash ở dòng 51. |
| 30–31 | Khởi tạo RNG bằng seed 42. Chọn ngẫu nhiên đều không hoàn lại tới 400 index từ tập hợp mọi ảnh, không chia hạn ngạch theo nguồn/lớp. |
| 34–38 | copies_of đọc lại ảnh i một lần. Với từng phép t, áp fn lên ảnh BGR gốc, đổi xám, tính sáu hash rồi lấy số bit khác so với H[k][i]. Mỗi dict gồm tên phép và sáu khoảng cách nguyên. Các biến thể cùng gốc có phụ thuộc thống kê. |
| 41–42 | Chạy copies_of theo tám luồng cho các index orig, trải hai tầng “gốc, biến thể” thành các hàng POS. Mỗi phép xuất hiện đúng một lần cho từng gốc nếu không lỗi. |
| 45–46 | Đọc tối đa 200 ảnh đầu trong orig, đổi xám trước khi tính thời gian, tạo dict sẽ chứa thời gian theo hash. Mẫu đo là một phần các ảnh gốc đã chọn. |
| 47–51 | Với mỗi (hàm,n), lấy mốc perf_counter, tính hash tuần tự trên mọi ảnh xám rồi chia thời gian cho số ảnh và nhân 1.000 thành ms/ảnh. Đã loại thời gian đọc file và đổi xám. Số đo phụ thuộc máy, thứ tự và tải hệ thống. |
| 54–57 | Đổi cột md5 và fruit thành mảng theo index ALL. Ghép dataset với nhãn thành khóa nhóm, tìm các vị trí thuộc từng khóa, chỉ giữ nhóm ít nhất hai ảnh để có cặp. |
| 58–62 | Trọng số của nhóm m ảnh là m(m−1), tỷ lệ với số cặp có thể lấy. Dựng hai danh sách index rỗng, lặp tới đủ N_NEG. Chọn nhóm theo trọng số chuẩn hóa rồi lấy hai vị trí khác nhau trong nhóm, không hoàn lại trong lần lấy này. |
| 63–66 | Bỏ lượt nếu trùng MD5 hoặc cùng khóa quả đã biết, nếu đạt thì thêm hai đầu vào I và J. Không lưu tập cặp đã rút, nên một cặp hoặc cặp đảo chiều có thể lặp ở các lượt khác. MD5 khác với fruit thiếu vẫn có thể là hai bản mã hóa lại của một ảnh. |
| 67–69 | Chuyển I,J thành mảng để lấy đồng loạt từng hàng H[k], đếm vị trí khác theo trục bit (axis=1) và tạo NEG gồm sáu cột. Cuối cùng in số cặp POS kèm phép nhân tạo ra chúng và số lượt NEG đạt điều kiện. |

<details>
<summary>Xem 69 dòng mã gốc của ô 23</summary>

```text
  1 │ # Bước 1: 6 hash cho mọi ảnh hợp lệ của các dataset vừa chạy EDA.
  2 │ # Bước 2: bản sao tổng hợp (đáp án "trùng"): N_ORIG ảnh x 7 phép biến đổi -> khoảng cách tới ảnh gốc.
  3 │ # Bước 3: cặp ảnh khác nhau (đáp án "không trùng"): cùng dataset + cùng nhãn (khó phân biệt nhất), khác MD5,
  4 │ #         BananaID thì khác quả -> khoảng cách giữa 2 ảnh.
  5 │
  6 │
  7 │ def fruit_of(dataset, filename):
  8 │     m = FRUIT_NAME.match(Path(filename).stem) if dataset == 'BananaID' else None
  9 │     return f'{m[1].lower()}|{m[2].lower()}|{int(m[3])}' if m else None
 10 │
 11 │
 12 │ def hash_file(path):
 13 │     bgr = read_bgr(path)
 14 │     return None if bgr is None else hash_all(to_gray(bgr))
 15 │
 16 │
 17 │ ALL = pd.concat([r['ok'][['path', 'filename', 'label', 'md5']].assign(dataset=r['name']) for r in RES.values()],
 18 │                 ignore_index=True)
 19 │ t0 = time.time()
 20 │ with ThreadPoolExecutor(8) as ex:                  # cv2 nhả GIL khi giải mã ảnh nên chạy luồng song song được
 21 │     hashes = list(ex.map(hash_file, ALL.path))
 22 │ keep = np.array([h is not None for h in hashes])
 23 │ ALL = ALL[keep].reset_index(drop=True)
 24 │ hashes = [h for h in hashes if h is not None]
 25 │ ALL['fruit'] = [fruit_of(d, f) for d, f in zip(ALL.dataset, ALL.filename)]
 26 │ H = {k: np.stack([h[k] for h in hashes]) for k in HASHES}       # H[k]: (số ảnh x số bit), kiểu bool
 27 │ print(f'Đã hash {len(ALL):,} ảnh ({(~keep).sum()} ảnh OpenCV không đọc được) trong {time.time() - t0:.0f}s')
 28 │
 29 │ # --- bản sao tổng hợp
 30 │ rng = np.random.default_rng(HC_SEED)
 31 │ orig = rng.choice(len(ALL), size=min(N_ORIG, len(ALL)), replace=False)
 32 │
 33 │
 34 │ def copies_of(i):
 35 │     """Khoảng cách (số bit khác) giữa ảnh i và 7 bản sao của nó, cho từng hash."""
 36 │     bgr = read_bgr(ALL.path[i])
 37 │     return [{'transform': t, **{k: int((H[k][i] != h[k]).sum()) for k in HASHES}}
 38 │             for t, h in ((t, hash_all(to_gray(fn(bgr)))) for t, fn in TRANSFORMS.items())]
 39 │
 40 │
 41 │ with ThreadPoolExecutor(8) as ex:
 42 │     POS = pd.DataFrame([row for rows in ex.map(copies_of, orig) for row in rows])
 43 │
 44 │ # --- thời gian tính mỗi hash (ms / ảnh), đo trên 200 ảnh xám
 45 │ grays = [to_gray(read_bgr(ALL.path[i])) for i in orig[:200]]
 46 │ TIME_MS = {}
 47 │ for k, (fn, n) in HASHES.items():
 48 │     t0 = time.perf_counter()
 49 │     for g in grays:
 50 │         fn(g, n)
 51 │     TIME_MS[k] = (time.perf_counter() - t0) / len(grays) * 1000
 52 │
 53 │ # --- cặp ảnh khác nhau, cùng dataset + cùng nhãn
 54 │ md5, fruit = ALL.md5.to_numpy(), ALL.fruit.to_numpy()
 55 │ key = (ALL.dataset + '|' + ALL.label.astype(str)).to_numpy()
 56 │ groups = [np.flatnonzero(key == k) for k in np.unique(key)]
 57 │ groups = [g for g in groups if len(g) > 1]
 58 │ weight = np.array([len(g) * (len(g) - 1) for g in groups], float)   # chọn nhóm theo số cặp có trong nhóm
 59 │ I, J = [], []
 60 │ while len(I) < N_NEG:
 61 │     g = groups[rng.choice(len(groups), p=weight / weight.sum())]
 62 │     i, j = rng.choice(g, 2, replace=False)
 63 │     if md5[i] == md5[j] or (fruit[i] is not None and fruit[i] == fruit[j]):
 64 │         continue                                   # cùng file / cùng quả: không phải "ảnh khác nhau"
 65 │     I.append(i)
 66 │     J.append(j)
 67 │ I, J = np.array(I), np.array(J)
 68 │ NEG = pd.DataFrame({k: (H[k][I] != H[k][J]).sum(1) for k in HASHES})
 69 │ print(f'Bản sao: {len(POS):,} cặp ({len(orig)} ảnh x {len(TRANSFORMS)} phép) | cặp khác nhau: {len(NEG):,}')
```

</details>

<a id="o-24"></a>

### Ô 24 · Tính AUC, FPR, recall và biểu đồ khoảng cách

| Dòng | Giải thích |
|---:|---|
| 6–8 | Khởi tạo danh sách tổng hợp. Với mỗi hash, lấy p là khoảng cách của các cặp bản sao POS và q là khoảng cách của cặp âm NEG. |
| 9 | Lấy phân vị 95% của p bằng method='higher', tức lấy quan sát ở vị trí làm tròn lên từ 0,95×(m−1) trong dãy đã sắp, rồi đổi int. So bằng ≤ giúp recall thực tế có thể vượt 95% khi nhiều khoảng cách bằng nhau. |
| 10 | Nhãn thật là 1 cho mọi bản sao và 0 cho mọi cặp âm. Nối hai dãy khoảng cách và đổi dấu để điểm cao đồng nghĩa giống nhau hơn. ROC AUC đánh giá xác suất điểm một cặp dương cao hơn điểm một cặp âm, cộng nửa xác suất khi hòa. |
| 11–16 | Ghi tên, độ dài, AUC bốn số lẻ, ngưỡng theo bit và phần trăm chiều dài, FPR=100×mean(q≤thr). Kèm trung vị khoảng cách dương và phân vị 1% khoảng cách âm (đều chia số bit rồi nhân 100), cùng thời gian tính hash ms/ảnh. |
| 17–21 | Lập bảng tổng hợp, sắp FPR tăng trước rồi AUC giảm nếu bằng, đánh lại index. Dựng ánh xạ THR95 từ tên sang ngưỡng nguyên. Lưu hash_summary.csv, in tiêu chí so và hiển thị bảng. |
| 24–28 | Gom POS theo phép biến đổi. Với mỗi hash đã xếp hạng, cố định t=THR95[k] khi tạo lambda, lấy tỷ lệ d≤t theo từng phép, làm tròn một số lẻ. Lưu hash_recall_by_transform.csv giữ tên phép ở index và hiển thị sau tiêu đề. |
| 31–34 | Tạo danh sách quy tắc vận hành. Với mỗi (k,thr,desc), tính recall trên từng phép ở đúng ngưỡng này. Bắt đầu hàng ghi mô tả, tên hash, ngưỡng bit và phần trăm bit. |
| 35–37 | Ghi recall toàn POS, phép có recall thấp nhất và trị số của nó (in phần trăm nguyên, nếu hòa chọn phép đầu theo thứ tự Series), cùng FPR trên toàn NEG làm tròn ba số lẻ. |
| 38–41 | Chuyển các hàng sang DataFrame, lưu hash_rules.csv, in tiêu đề và hiển thị. Ba hàng tương ứng ba quy tắc dHash trong source; pHash 10/24 được đánh giá ở ô 27. |
| 45–47 | Mở hình 2×3 cỡ 15×7, dùng chung trục x. Lấy các trục theo từng cột (chuyển vị rồi ravel) để mỗi họ hash chiếm một cột, hai độ dài nằm ở hai hàng. Chọn 61 biên từ 0 tới 60 tạo 60 khoảng rộng một điểm phần trăm. |
| 48–50 | Đổi khoảng cách mỗi cặp sang % số bit, vẽ hai histogram POS/NEG với cùng biên, mật độ và độ đục 0,6. Khoảng cách >60% nằm ngoài biểu đồ; density chuẩn hóa phần nằm trong biên. Vạch đứt đen rộng 1 đánh dấu THR95 tương ứng. |
| 51–55 | Tra bảng tổng hợp theo tên hash, dùng AUC và FPR@95% trong tiêu đề từng trục, ghi đơn vị x là % bit khác. Ô trên trái mang chú giải, tiêu đề chung nhắc cặp âm cùng nguồn/cùng nhãn. |
| 56–58 | Chỉnh bố cục, lưu hash_distance_hist.png 120 dpi và cắt lề, rồi hiển thị. |

<details>
<summary>Xem 58 dòng mã gốc của ô 24</summary>

```text
  1 │ # So 6 hash trên đáp án đã biết:
  2 │ #   AUC            xác suất 1 cặp ảnh khác nhau xa hơn 1 cặp bản sao (1 = tách hoàn hảo, 0.5 = đoán bừa)
  3 │ #   ngưỡng @95%    số bit nhỏ nhất bắt được 95% bản sao
  4 │ #   FPR @95%       ở ngưỡng đó, bao nhiêu % cặp ảnh KHÁC NHAU bị coi nhầm là trùng (càng nhỏ càng tốt)
  5 │ # Hash tốt nhất cho lọc trùng = FPR @95% nhỏ nhất (bắt đủ bản sao mà ít xoá nhầm ảnh khác).
  6 │ summary = []
  7 │ for k in HASHES:
  8 │     p, q = POS[k].to_numpy(), NEG[k].to_numpy()
  9 │     thr = int(np.quantile(p, TARGET_RECALL, method='higher'))
 10 │     auc = roc_auc_score(np.r_[np.ones(len(p)), np.zeros(len(q))], -np.r_[p, q])   # khoảng cách nhỏ = giống
 11 │     summary.append({'hash': k, 'số bit': BITS[k], 'AUC': round(auc, 4),
 12 │                     'ngưỡng @95% (bit)': thr, 'ngưỡng @95% (% bit)': round(thr / BITS[k] * 100, 1),
 13 │                     'FPR @95% (%)': round((q <= thr).mean() * 100, 3),
 14 │                     'bản sao: trung vị (% bit)': round(np.median(p) / BITS[k] * 100, 1),
 15 │                     'ảnh khác: phân vị 1% (% bit)': round(np.quantile(q, 0.01) / BITS[k] * 100, 1),
 16 │                     'ms / ảnh': round(TIME_MS[k], 3)})
 17 │ summary = pd.DataFrame(summary).sort_values(['FPR @95% (%)', 'AUC'], ascending=[True, False]).reset_index(drop=True)
 18 │ THR95 = dict(zip(summary.hash, summary['ngưỡng @95% (bit)']))
 19 │ summary.to_csv(HC_DIR / 'hash_summary.csv', index=False)
 20 │ print(f'So 6 hash ở cùng mức bắt {TARGET_RECALL:.0%} bản sao (sắp theo FPR tăng dần)')
 21 │ display(summary)
 22 │
 23 │ # Tỉ lệ bắt được bản sao theo từng phép biến đổi, mỗi hash ở ngưỡng @95% của nó: phép nào làm hash "gãy"?
 24 │ by_tf = pd.DataFrame({k: POS.groupby('transform')[k].apply(lambda d, t=THR95[k]: (d <= t).mean() * 100)
 25 │                       for k in summary.hash}).round(1)
 26 │ by_tf.to_csv(HC_DIR / 'hash_recall_by_transform.csv')
 27 │ print('Tỉ lệ bắt được bản sao (%) theo phép biến đổi, ở ngưỡng @95% của từng hash')
 28 │ display(by_tf)
 29 │
 30 │ # Các quy tắc thật: dHash 64 bit của EDA cũ và dHash 256 bit của preprocessing, ở đúng ngưỡng đang dùng
 31 │ rules = []
 32 │ for k, thr, desc in RULES:
 33 │     rec = POS.groupby('transform')[k].apply(lambda d: (d <= thr).mean() * 100)
 34 │     rules.append({'quy tắc': desc, 'hash': k, 'ngưỡng (bit)': thr, 'ngưỡng (% bit)': round(thr / BITS[k] * 100, 1),
 35 │                   'bắt bản sao (%)': round((POS[k] <= thr).mean() * 100, 1),
 36 │                   'phép biến đổi khó nhất': f'{rec.idxmin()} ({rec.min():.0f}%)',
 37 │                   'FPR: ảnh khác bị coi là trùng (%)': round((NEG[k] <= thr).mean() * 100, 3)})
 38 │ rules = pd.DataFrame(rules)
 39 │ rules.to_csv(HC_DIR / 'hash_rules.csv', index=False)
 40 │ print('Quy tắc thật đang / đã dùng')
 41 │ display(rules)
 42 │
 43 │ # Phân bố khoảng cách (% bit khác): xanh = bản sao (nên gần 0), cam = ảnh khác nhau (nên xa);
 44 │ # 2 phân bố càng tách rời thì hash càng dễ đặt ngưỡng. Vạch đứt = ngưỡng @95%.
 45 │ fig, axes = plt.subplots(2, 3, figsize=(15, 7), sharex=True)
 46 │ for ax, k in zip(axes.T.ravel(), HASHES):
 47 │     bins = np.linspace(0, 60, 61)
 48 │     ax.hist(POS[k] / BITS[k] * 100, bins=bins, density=True, alpha=.6, label='bản sao')
 49 │     ax.hist(NEG[k] / BITS[k] * 100, bins=bins, density=True, alpha=.6, label='ảnh khác nhau')
 50 │     ax.axvline(THR95[k] / BITS[k] * 100, color='k', ls='--', lw=1)
 51 │     row = summary.set_index('hash').loc[k]
 52 │     ax.set_title(f'{k}: AUC {row["AUC"]:.3f} | FPR@95% {row["FPR @95% (%)"]}%', fontsize=9)
 53 │     ax.set_xlabel('% bit khác nhau')
 54 │ axes[0, 0].legend(fontsize=8)
 55 │ fig.suptitle('Khoảng cách Hamming: bản sao tổng hợp vs ảnh khác nhau (cùng dataset, cùng nhãn)', fontweight='bold')
 56 │ plt.tight_layout()
 57 │ fig.savefig(HC_DIR / 'hash_distance_hist.png', dpi=120, bbox_inches='tight')
 58 │ plt.show()
```

</details>

<a id="o-25"></a>

### Ô 25 · Đếm cặp trên ảnh thật và xem ví dụ bất đồng

| Dòng | Giải thích |
|---:|---|
| 7–9 | real_pairs nhận tên hash và số bit khác tối đa. sklearn dùng khoảng cách Hamming dạng tỷ số, vì vậy bán kính là thr/BITS[k] cộng 10⁻⁹ để tránh lỗi số thực sát biên. Tạo đồ thị liên kết rồi lấy các tọa độ khác 0 ở tam giác trên k=1, bỏ tự so và cạnh hai chiều bị đếm đôi. |
| 12–13 | Đổi dataset và nhãn sang mảng, nhãn ép chuỗi để so được. Với n ảnh có n(n−1)/2 cặp không thứ tự, là tổng số cặp trước khi lọc theo hash hoặc nhãn. |
| 14–16 | Danh sách kiểm tra gồm ba quy tắc đang khai báo cộng mỗi hash ở ngưỡng THR95. Khởi tạo danh sách thống kê và từ điển cache cặp có khóa (hash,ngưỡng), lặp qua từng quy tắc. |
| 17–20 | Ước tính khối lượng bằng FPR trên NEG nhân tổng số cặp mọi nguồn. Khi vượt MAX_REAL_PAIRS, thêm một hàng ghi ước lượng và bỏ phép tính thật. NEG chỉ lấy cùng nguồn cùng nhãn, nên đây là ước lượng tài nguyên thô; với 6.275 ảnh, toàn bộ chỉ có 19.684.675 cặp, thấp hơn chặn 30 triệu. |
| 21–24 | Tìm hai mảng index a,b thỏa bán kính, lưu PAIRS. same_ds đánh dấu hai đầu cùng nguồn, both_fruit yêu cầu cả hai có khóa quả. So sánh từng phần tử với None trên mảng object là chủ đích của dòng 24. |
| 25–29 | Mỗi hàng ghi ngưỡng và số cạnh, số ảnh phân biệt tham gia qua union1d, số cạnh xuyên nguồn. Tính tỷ lệ khác nhãn CHỈ trên cạnh cùng nguồn và tỷ lệ khác khóa quả CHỈ trên cạnh hai đầu có ID BananaID. Nhánh dự phòng ghi 0 khi mẫu số bằng 0; khi đó 0 không mang nghĩa đã quan sát tỷ lệ chính xác. |
| 30–33 | Lập bảng, ghi hash_real_pairs.csv, in số ảnh làm mẫu và hiển thị kết quả. Một cạnh khác nhãn cũng có thể là cùng file bị gán nhãn sai, nên phép kiểm này là dấu hiệu cần xem ảnh. |
| 36–39 | Nếu có cache cho dHash-64≤6, lấy hai mảng index. Tính lại khoảng cách dHash-256 từng cặp ở chính hai đầu ấy rồi lấy vị trí có khoảng cách >16. Các cặp này được hai quy tắc đánh giá khác nhau. |
| 40–42 | In số cặp bất đồng trên tổng số cặp của quy tắc cũ. Dùng seed 42 để chọn tối đa sáu cặp trong nhóm bất đồng, không hoàn lại. Có mẫu thì mới vẽ. |
| 43–46 | Mỗi cột là một cặp, hình hai hàng, rộng 2,6 inch/cột và cao 5,6. squeeze=False giữ chỉ số hai chiều. Lặp mỗi vị trí mẫu, lấy index ảnh thật i,j rồi đếm lại số bit khác của dHash 64 cho nhãn hình. |
| 47–50 | Duyệt hai đầu cặp theo hàng. Đọc BGR, chuyển sang RGB để matplotlib vẽ đúng màu, gắn 12 ký tự đầu tên nguồn cùng nhãn, tắt trục ảnh. |
| 51–52 | Đặt chữ ngay bên dưới ảnh thứ hai với cả khoảng cách 64 và 256. (0,5; −0,08) là tọa độ tương đối của trục nhờ transAxes, chữ căn giữa và căn trên. |
| 53–56 | Đặt tiêu đề mời kiểm tra ảnh bằng mắt, chỉnh lề, ghi only_dhash64_pairs.png 120 dpi cắt lề và hiển thị. Sáu cặp minh họa được lấy từ nhóm bất đồng nên không đại diện ngẫu nhiên cho toàn bộ ảnh. |

<details>
<summary>Xem 56 dòng mã gốc của ô 25</summary>

```text
  1 │ # Kiểm tra trên dữ liệu thật (không có đáp án, nên dùng dấu hiệu "chắc chắn không phải trùng"):
  2 │ #   cặp cùng dataset nhưng KHÁC NHÃN   -> 1 ảnh không thể vừa chín vừa xanh: thường là 2 quả khác nhau bị coi nhầm
  3 │ #   cặp BananaID KHÁC QUẢ (ID khác)    -> chắc chắn 2 quả khác nhau
  4 │ # Tỉ lệ 2 loại cặp này càng cao thì quy tắc càng xoá / gom nhầm nhiều.
  5 │
  6 │
  7 │ def real_pairs(k, thr):
  8 │     graph = radius_neighbors_graph(H[k], radius=thr / BITS[k] + 1e-9, metric='hamming')
  9 │     return sparse.triu(graph, k=1).nonzero()
 10 │
 11 │
 12 │ ds, lab = ALL.dataset.to_numpy(), ALL.label.astype(str).to_numpy()
 13 │ n_all_pairs = len(ALL) * (len(ALL) - 1) / 2
 14 │ checks = [(k, thr, desc) for k, thr, desc in RULES] + [(k, THR95[k], f'{k} @95%') for k in summary.hash]
 15 │ real, PAIRS = [], {}
 16 │ for k, thr, desc in checks:
 17 │     est = (NEG[k] <= thr).mean() * n_all_pairs                   # ước tính số cặp theo FPR
 18 │     if est > MAX_REAL_PAIRS:
 19 │         real.append({'quy tắc': desc, 'ngưỡng (bit)': thr, 'số cặp': f'~{est:,.0f} (bỏ qua, quá nhiều)'})
 20 │         continue
 21 │     a, b = real_pairs(k, thr)
 22 │     PAIRS[k, thr] = (a, b)
 23 │     same_ds = ds[a] == ds[b]
 24 │     both_fruit = (fruit[a] != None) & (fruit[b] != None)          # noqa: E711 (so phần tử với None)
 25 │     real.append({'quy tắc': desc, 'ngưỡng (bit)': thr, 'số cặp': len(a),
 26 │                  'số ảnh dính vào ≥ 1 cặp': len(np.union1d(a, b)),
 27 │                  'cặp khác dataset': int((~same_ds).sum()),
 28 │                  'cùng dataset nhưng khác nhãn (%)': round((lab[a] != lab[b])[same_ds].mean() * 100, 1) if same_ds.any() else 0.0,
 29 │                  'BananaID khác quả (%)': round((fruit[a] != fruit[b])[both_fruit].mean() * 100, 1) if both_fruit.any() else 0.0})
 30 │ real = pd.DataFrame(real)
 31 │ real.to_csv(HC_DIR / 'hash_real_pairs.csv', index=False)
 32 │ print(f'Áp từng quy tắc lên {len(ALL):,} ảnh thật')
 33 │ display(real)
 34 │
 35 │ # Ví dụ: cặp mà dHash 64 bit (EDA cũ, <= 6 bit) coi là trùng nhưng dHash 256 bit coi là khác (> 16 bit)
 36 │ if ('dHash-64', 6) in PAIRS:
 37 │     a, b = PAIRS['dHash-64', 6]
 38 │     d256 = (H['dHash-256'][a] != H['dHash-256'][b]).sum(1)
 39 │     only_old = np.flatnonzero(d256 > 16)
 40 │     print(f'{len(only_old):,} / {len(a):,} cặp chỉ dHash 64 bit coi là trùng (dHash 256 bit khác > 16 bit)')
 41 │     show = np.random.default_rng(HC_SEED).choice(only_old, size=min(6, len(only_old)), replace=False)
 42 │     if len(show):
 43 │         fig, axes = plt.subplots(2, len(show), figsize=(2.6 * len(show), 5.6), squeeze=False)
 44 │         for c, s in enumerate(show):
 45 │             i, j = a[s], b[s]
 46 │             d64 = int((H['dHash-64'][i] != H['dHash-64'][j]).sum())
 47 │             for r, x in enumerate((i, j)):
 48 │                 axes[r, c].imshow(cv2.cvtColor(read_bgr(ALL.path[x]), cv2.COLOR_BGR2RGB))
 49 │                 axes[r, c].set_title(f'{ALL.dataset[x][:12]} | {lab[x]}', fontsize=7)
 50 │                 axes[r, c].axis('off')
 51 │             axes[1, c].text(0.5, -0.08, f'64 bit: {d64} bit | 256 bit: {d256[s]} bit', fontsize=7,
 52 │                             ha='center', va='top', transform=axes[1, c].transAxes)
 53 │         fig.suptitle('dHash 64 bit coi là trùng, dHash 256 bit coi là khác: có thật là cùng 1 ảnh?', fontweight='bold')
 54 │         plt.tight_layout()
 55 │         fig.savefig(HC_DIR / 'only_dhash64_pairs.png', dpi=120, bbox_inches='tight')
 56 │         plt.show()
```

</details>

<a id="o-27"></a>

### Ô 27 · Kiểm chứng Recall/FPR pHash-256 tại các ngưỡng nguyên

| Dòng | Giải thích |
|---:|---|
| 1 | Danh sách ngưỡng cần so, gồm hai ngưỡng vận hành 10/24 và 78 để đối chiếu. Không tự thay ngưỡng preprocessing. |
| 3–6 | Lấy Series khoảng cách của pHash-256 từ POS/NEG; mặt nạ crop xác định đúng 400 cặp cắt viền. |
| 8–18 | Duyệt từng ngưỡng; so `<=` theo từng cặp, lấy mean Boolean thành recall/FPR, sum trên NEG thành số lượt âm nhận nhầm. `~crop` chọn 2.400 cặp ngoài crop, `crop` chọn 400 cặp crop. |
| 20–27 | Tạo bảng, làm tròn ba số lẻ, hiển thị và lưu CSV không index. |
| 29–33 | Mỗi ngưỡng là một cột; groupby theo phép biến đổi, tính tỷ lệ cặp đạt ngưỡng trong nhóm. Mỗi hàng có mẫu số 400; làm tròn hai số lẻ. |
| 35–39 | Hiển thị, ghi CSV giữ index tên phép biến đổi. Không tạo dữ liệu huấn luyện mới. |

<details>
<summary>Xem 39 dòng mã gốc của ô 27</summary>

```text
  1 │ thresholds = [4, 6, 8, 10, 12, 16, 20, 24, 28, 32, 40, 78]
  2 │
  3 │ pos = POS["pHash-256"]
  4 │ neg = NEG["pHash-256"]
  5 │
  6 │ crop = POS["transform"] == "cắt viền 5%"
  7 │
  8 │ rows = []
  9 │
 10 │ for t in thresholds:
 11 │     rows.append({
 12 │         "threshold": t,
 13 │         "Recall (%)": (pos <= t).mean() * 100,
 14 │         "Recall no crop (%)": (pos[~crop] <= t).mean() * 100,
 15 │         "Recall crop (%)": (pos[crop] <= t).mean() * 100,
 16 │         "False positives": (neg <= t).sum(),
 17 │         "FPR (%)": (neg <= t).mean() * 100
 18 │     })
 19 │
 20 │ phash_sweep = pd.DataFrame(rows).round(3)
 21 │
 22 │ display(phash_sweep)
 23 │
 24 │ phash_sweep.to_csv(
 25 │     HC_DIR / "phash256_operating_thresholds.csv",
 26 │     index=False
 27 │ )
 28 │
 29 │ recall_by_transform = pd.DataFrame({
 30 │     t: POS.groupby("transform")["pHash-256"]
 31 │           .apply(lambda d: (d <= t).mean() * 100)
 32 │     for t in thresholds
 33 │ }).round(2)
 34 │
 35 │ display(recall_by_transform)
 36 │
 37 │ recall_by_transform.to_csv(
 38 │     HC_DIR / "phash256_recall_by_threshold.csv"
 39 │ )
```

</details>

<a id="o-28"></a>

### Ô 28 · Quét pHash-256 trên ảnh thật và đo khả năng phát hiện cùng Fruit ID

| Dòng | Giải thích |
|---:|---|
| 1–4 | Dùng combinations để đếm cặp cùng ID; gọi real_pairs tại ngưỡng lớn nhất (78), nhận hai mảng chỉ số cặp. |
| 6–9 | Lấy MD5, ID quả, nhãn và nguồn từ ALL đúng thứ tự hàng của H. |
| 11–15 | Loại các cặp MD5 trùng, đếm vị trí bit khác giữa từng cặp pHash. `dist` có một giá trị cho mỗi cặp còn lại. |
| 17–22 | `notna` nhận ID đã biết; cả hai đầu phải có ID để so cùng/khác quả. Không đánh đồng giá trị thiếu với cùng quả. |
| 24–30 | Duyệt từng nhóm ID, tạo mọi cặp không thứ tự, chỉ đếm nếu MD5 khác. ALL được reset index trong ô 23, nên index dùng được cho mảng md5. Output mẫu số 2.940. |
| 33–37 | Với mỗi ngưỡng, lọc lại `dist`; đếm các cặp cùng quả đạt ngưỡng. Không cần tìm lân cận lại cho từng ngưỡng. |
| 39–53 | Ghi số cặp, khác nguồn, khác nhãn trong cùng nguồn, cùng/khác ID. Recall cùng quả = found_same/total_same × 100; nếu mẫu số 0 trả NaN. Không phải recall bản sao tổng hợp hay FPR. |
| 55–63 | Làm tròn ba số lẻ, in mẫu số, hiển thị và lưu CSV. Tất cả thống kê trước lọc trùng, không xóa ảnh hay chia tập. |

<details>
<summary>Xem 63 dòng mã gốc của ô 28</summary>

```text
  1 │ from itertools import combinations
  2 │
  3 │ # 1. Tìm các cặp gần nhau tại ngưỡng lớn nhất
  4 │ a, b = real_pairs("pHash-256", max(thresholds))
  5 │
  6 │ md5 = ALL["md5"].to_numpy()
  7 │ fruit = ALL["fruit"].to_numpy()
  8 │ labels = ALL["label"].to_numpy()
  9 │ datasets = ALL["dataset"].to_numpy()
 10 │
 11 │ # Bỏ các cặp trùng MD5 vì đã được xử lý riêng
 12 │ keep = md5[a] != md5[b]
 13 │ a, b = a[keep], b[keep]
 14 │
 15 │ dist = (H["pHash-256"][a] != H["pHash-256"][b]).sum(axis=1)
 16 │
 17 │ # 2. Xác định các cặp cùng quả và khác quả
 18 │ known = ALL["fruit"].notna().to_numpy()
 19 │
 20 │ both_known = known[a] & known[b]
 21 │ same_fruit = both_known & (fruit[a] == fruit[b])
 22 │ diff_fruit = both_known & (fruit[a] != fruit[b])
 23 │
 24 │ # 3. Đếm tổng số cặp cùng quả nhưng khác MD5
 25 │ total_same = 0
 26 │
 27 │ for _, group in ALL.dropna(subset=["fruit"]).groupby("fruit"):
 28 │     for i, j in combinations(group.index, 2):
 29 │         if md5[i] != md5[j]:
 30 │             total_same += 1
 31 │
 32 │ # 4. Khảo sát từng ngưỡng
 33 │ rows_real = []
 34 │
 35 │ for t in thresholds:
 36 │     k = dist <= t
 37 │     found_same = (k & same_fruit).sum()
 38 │
 39 │     rows_real.append({
 40 │         "threshold": t,
 41 │         "pairs": k.sum(),
 42 │         "cross_dataset": (k & (datasets[a] != datasets[b])).sum(),
 43 │         "cross_label_same_dataset": (
 44 │             k & (datasets[a] == datasets[b]) &
 45 │             (labels[a] != labels[b])
 46 │         ).sum(),
 47 │         "same_fruit": found_same,
 48 │         "different_fruit": (k & diff_fruit).sum(),
 49 │         "same_fruit_recall (%)": (
 50 │             100 * found_same / total_same
 51 │             if total_same else np.nan
 52 │         )
 53 │     })
 54 │
 55 │ real_sweep = pd.DataFrame(rows_real).round(3)
 56 │
 57 │ print("Tổng cặp cùng quả khác MD5:", total_same)
 58 │ display(real_sweep)
 59 │
 60 │ real_sweep.to_csv(
 61 │     HC_DIR / "phash256_real_sweep.csv",
 62 │     index=False
 63 │ )
```

</details>

<a id="o-31"></a>

### Ô 31 · Kiểm kê các tệp đã ghi

| Dòng | Giải thích |
|---:|---|
| 1–4 | Duyệt từng kết quả và in thư mục nguồn. Liệt kê trực tiếp các mục theo tên đã sắp, lấy số byte chia 1.024, ghi một số lẻ kèm tên. Nhãn in “KB” thực chất tương ứng KiB. |
| 5–7 | In đường dẫn thư mục fingerprints, liệt kê các CSV và dung lượng với cùng cách định dạng. |
| 8–11 | Kiểm tra hash_compare có tồn tại rồi mới in đường dẫn và các mục trực tiếp theo tên cùng dung lượng. Danh mục phản ánh những gì đang nằm trên đĩa lúc ô chạy, có thể gồm sản phẩm phiên trước. File tổng hợp so_sanh_dataset.txt/.csv ở gốc WORK_DIR không thuộc ba vòng liệt kê này. |

<details>
<summary>Xem 11 dòng mã gốc của ô 31</summary>

```text
  1 │ for r in RES.values():
  2 │     print(f'\n{r["out"]}')
  3 │     for f in sorted(r['out'].iterdir()):
  4 │         print(f'  {f.stat().st_size/1024:>8.1f} KB  {f.name}')
  5 │ print(f'\n{FP_DIR}')
  6 │ for f in sorted(FP_DIR.iterdir()):
  7 │     print(f'  {f.stat().st_size/1024:>8.1f} KB  {f.name}')
  8 │ if (WORK_DIR / 'hash_compare').exists():
  9 │     print(f'\n{WORK_DIR / "hash_compare"}')
 10 │     for f in sorted((WORK_DIR / 'hash_compare').iterdir()):
 11 │         print(f'  {f.stat().st_size/1024:>8.1f} KB  {f.name}')
```

</details>
