# Từ results.csv đến bảng so sánh bốn mô hình

[Mục lục](README.md) · [Notebook gốc](../../notebooks/compare.ipynb)

## Một hàng results.csv đại diện cho điều gì?

Khóa logic là (model, config, scheme, split). Ví dụ, hàng (svm_color, linear_nomask, mixed, test) là điểm của SVM HSV dùng toàn ảnh, fit theo mixed, dự đoán trên 889 ảnh test. Hàng (svm_color, linear_nomask, external, external) dùng cùng loại cấu hình nhưng SVM đã được fit lại chỉ từ hai nguồn nội bộ. Việc gắn đúng cả scheme và split tránh nhầm 755 ảnh test nội bộ của external với 813 ảnh BananaImageBD.

Ba SVM có hai cấu hình mask mỗi loại. ResNet18 có 2 chế độ mask × 3 seed = 6 cấu hình. Phép chọn ở cell 7 trả một đại diện cho từng họ mô hình dựa vào validation mixed. Seed 44 không mask đạt test mixed 0,886, cao hơn seed 42 (0,875), nhưng seed 42 có validation mixed tốt hơn. Dùng quy tắc đã đặt trước giúp tránh chọn theo điểm test.

**Ví dụ đọc một ô.** ResNet18 trên BD có macro-F1 0,592 ± 0,016. 0,592 là điểm đo trên 813 ảnh. 0,016 là SD bootstrap theo ảnh trong lượt đã chọn. Bảng trung bình ba seed của notebook ResNet18 trả 0,591 ± 0,006 cho không mask trên BD. Hai đại lượng sau dấu ± trả lời hai câu hỏi khác nhau. Trong bảng mask, delta được tính từ số gốc rồi mới làm tròn, nên có thể lệch 0,001 khi trừ hai số chỉ hiển thị ba chữ số.

Giới hạn diễn giải: validation mixed cũng có ảnh từ nguồn BD. Cách chọn cấu hình ở bảng chính có tiếp xúc gián tiếp với miền BD qua bước chọn, dù từng mô hình của scheme external chỉ fit trên hai nguồn nội bộ. Đối chiếu cùng các lựa chọn bằng validation thuộc scheme external vẫn cho ba SVM không mask và ResNet18 không mask seed 42 trong các lần chạy hiện có. [Bảng kết quả và ma trận nhầm lẫn](../../notebooks/compare.ipynb)

## Đối chiếu theo từng cell

[Chọn cấu hình](#cell-7) · [Kết quả mixed](#cell-10) · [Kiểm định ngoài](#cell-11) · [F1 từng lớp](#cell-17) · [So sánh mask](#cell-19)

Số cell bắt đầu từ 1, tính cả các cell Markdown. Số dòng bắt đầu từ 1 bên trong từng cell. Bảng giữ nguyên mã thực thi, rút chú thích ở cuối dòng khi đã giải nghĩa. Các dòng nối cùng biểu thức được đọc chung.

<a id="cell-3"></a>

### Cell 3 · Chỉ đường tới bốn bảng kết quả

| Dòng | Mã nguồn | Ý nghĩa trong thí nghiệm |
|---:|---|---|
| 2–7 | <code>RESULT_FILES = {</code><br><code>&quot;svm_color&quot;: &quot;/kaggle/input/notebooks/kimlunl/svm-color/svm_color/results.csv&quot;,</code><br><code>&quot;svm_hog&quot;: &quot;/kaggle/input/notebooks/anhnguyen7508/cs231-hog-svm/svm_hog/results.csv&quot;,</code><br><code>&quot;svm_hog_color&quot;: &quot;/kaggle/input/notebooks/anhnguyen7508/cs231-hog-svm-color/svm_hog_color/results.csv&quot;,</code><br><code>&quot;resnet18&quot;: &quot;/kaggle/input/notebooks/itis4me/resnet18/resnet18/results.csv&quot;,</code><br><code>}</code> | Tạo từ điển có một đầu vào CSV cho từng họ mô hình, theo thứ tự HSV, HOG, HOG + HSV và ResNet18. Mỗi đường dẫn trỏ đến output notebook tương ứng đã gắn làm Kaggle Input. |
| 8 | <code>OUTPUT_DIR = &quot;/kaggle/working/compare&quot;</code> | Chọn thư mục làm việc để ghi bảng tổng hợp và hình. |

<a id="cell-4"></a>

### Cell 4 · Đọc số liệu và vẽ ma trận

| Dòng | Mã nguồn | Ý nghĩa trong thí nghiệm |
|---:|---|---|
| 2 | <code>import json</code> | Giải mã chuỗi JSON trong cột cm về ma trận số đếm. |
| 3 | <code>import os</code> | Tạo thư mục để ghi các bảng và hình của phần so sánh. |
| 5 | <code>import matplotlib.pyplot as plt</code> | Vẽ các cặp cột và các ma trận nhầm lẫn cho bốn mô hình. |
| 6 | <code>import numpy as np</code> | Chuyển ma trận đếm sang ndarray và chia theo tổng từng hàng để có tỷ lệ theo nhãn thật. |
| 7 | <code>import pandas as pd</code> | Đọc CSV, ghép các bản ghi theo cấu hình, lọc đúng tập rồi tạo bảng so sánh. |
| 9 | <code>CLASS_NAMES = [&quot;Unripe&quot;, &quot;Half_Ripe&quot;, &quot;Ripe&quot;, &quot;Overripe&quot;]</code> | Cố định thứ tự nhãn cho các trục của ma trận và tên cột F1. |
| 10 | <code>METRICS = [&quot;accuracy&quot;, &quot;precision_macro&quot;, &quot;recall_macro&quot;, &quot;f1_macro&quot;]</code> | Liệt kê các chỉ số và tìm từng cột SD tương ứng để trình bày kết quả đã tính ở notebook mô hình. |
| 13–14 | <code>def summary_table(results, split, scheme):</code><br><code>&quot;&quot;&quot;Bảng &quot;mean ± std&quot; cho slide, sắp theo macro-F1 giảm dần.&quot;&quot;&quot;</code> | Hàm định dạng một bảng để đọc và trình bày. |
| 16 | <code>r = results[(results.split == split) &amp; (results.scheme == scheme)].sort_values(&quot;f1_macro&quot;, ascending=False)</code> | Giữ đúng cả scheme và split rồi sắp giảm theo macro-F1. Chỉ lọc split=test có thể trộn hai tập nội bộ khác nhau. |
| 17 | <code>table = r[[&quot;model&quot;, &quot;config&quot;]].copy()</code> | Sao chép tên mô hình và cấu hình để tạo bảng hiển thị riêng. |
| 18–19 | <code>for m in METRICS:</code><br><code>table[m] = [f&quot;{mean:.3f} ± {std:.3f}&quot; for mean, std in zip(r[m], r[f&quot;{m}_std&quot;])]</code> | Theo từng chỉ số, ghép điểm thực và SD thành chuỗi ba số lẻ có dấu ±. Tên biến mean ở đây đọc giá trị điểm thực. |
| 20 | <code>return table.reset_index(drop=True)</code> | Đánh số hàng lại sau khi sắp xếp. |
| 23–25 | <code>def as_array(cm):</code><br><code>&quot;&quot;&quot;Ma trận nhầm lẫn từ chuỗi JSON (cột cm của results.csv) hoặc list.&quot;&quot;&quot;</code><br><code>return np.array(json.loads(cm) if isinstance(cm, str) else cm)</code> | Nếu ma trận là chuỗi CSV thì giải mã JSON, nếu đã ở dạng list thì dùng trực tiếp. Cả hai được đổi thành ndarray. |
| 28–30 | <code>def plot_confusion(cm, title=&quot;&quot;, ax=None):</code><br><code>&quot;&quot;&quot;Ma trận nhầm lẫn chuẩn hoá theo hàng (= recall từng lớp), ô ghi cả số ảnh.&quot;&quot;&quot;</code><br><code>cm = as_array(cm)</code> | Nhận ma trận cùng tiêu đề và trục tùy chọn, rồi chuẩn hóa kiểu dữ liệu bằng hàm trên. |
| 32 | <code>ratio = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)</code> | Chia từng ô cho tổng của hàng nhãn thật. Giữ trục cột cho broadcasting và dùng mẫu số tối thiểu 1 ở hàng trống. |
| 33–34 | <code>if ax is None:</code><br><code>_, ax = plt.subplots(figsize=(4.6, 4))</code> | Khi người gọi chưa cấp trục vẽ, tạo một khung hình 4,6 × 4 inch. |
| 35 | <code>ax.imshow(ratio, cmap=&quot;Blues&quot;, vmin=0, vmax=1)</code> | Tô ô theo tỷ lệ trong hàng, cố định dải màu từ 0 đến 1 để các hình so sánh được. |
| 36–37 | <code>for i in range(len(cm)):</code><br><code>for j in range(len(cm)):</code> | Duyệt từng hàng thật và từng cột dự đoán. |
| 39–40 | <code>ax.text(j, i, f&quot;{ratio[i, j]:.2f}\n({cm[i, j]})&quot;, ha=&quot;center&quot;, va=&quot;center&quot;, fontsize=8,</code><br><code>color=&quot;white&quot; if ratio[i, j] &gt; 0.5 else &quot;black&quot;)</code> | Đặt tỷ lệ hai số lẻ và số ảnh chính xác vào tâm ô. Đổi chữ sang trắng trên nền có tỷ lệ vượt 0,5 để dễ đọc. |
| 41 | <code>ax.set_xticks(range(len(cm)), CLASS_NAMES, rotation=30, ha=&quot;right&quot;)</code> | Gắn nhãn cột theo thứ tự lớp. Xoay 30° để tên không đè nhau. |
| 42 | <code>ax.set_yticks(range(len(cm)), CLASS_NAMES)</code> | Dùng cùng thứ tự cho các hàng nhãn thật. |
| 43–44 | <code>ax.set_xlabel(&quot;Dự đoán&quot;)</code><br><code>ax.set_ylabel(&quot;Nhãn thật&quot;)</code> | Ghi rõ chiều dự đoán trên trục ngang và chiều nhãn thật trên trục dọc. |
| 45–46 | <code>ax.set_title(title, fontsize=10)</code><br><code>return ax</code> | Đặt tiêu đề và trả trục để có thể bố trí nhiều mô hình cạnh nhau. |

<a id="cell-5"></a>

### Cell 5 · Gom kết quả và đếm cấu hình

| Dòng | Mã nguồn | Ý nghĩa trong thí nghiệm |
|---:|---|---|
| 2 | <code>results = pd.concat([pd.read_csv(path) for path in RESULT_FILES.values() if path], ignore_index=True)</code> | Đọc từng đường dẫn khác rỗng bằng pandas rồi nối dọc. ignore_index=True cấp lại chỉ số. Điều kiện if path chỉ bỏ chuỗi rỗng, đường dẫn sai vẫn gây lỗi. |
| 3 | <code>results.groupby(&quot;model&quot;).config.nunique()</code> | Đếm số tên config phân biệt của từng model. Kết quả là 2, 2, 2 và 6. Mỗi config có thêm nhiều dòng ứng với scheme/split. |

**Output đã lưu**

```text
model
resnet18         6
svm_color        2
svm_hog          2
svm_hog_color    2
Name: config, dtype: int64
```

<a id="cell-7"></a>

### Cell 7 · Chọn theo validation

| Dòng | Mã nguồn | Ý nghĩa trong thí nghiệm |
|---:|---|---|
| 2 | <code>val = results[(results.split == &quot;val&quot;) &amp; (results.scheme == &quot;mixed&quot;)]</code> | Lọc đúng hai điều kiện val và mixed. Dữ liệu test và kiểm định ngoài chưa tham gia phép xếp hạng. |
| 3 | <code>best = val.sort_values(&quot;f1_macro&quot;, ascending=False).groupby(&quot;model&quot;).head(1)[[&quot;model&quot;, &quot;config&quot;]]</code> | Xếp giảm dần theo macro-F1. Lấy hàng đầu trong mỗi nhóm model, giữ cặp (model, config) làm khóa. Không có tiêu chí phụ rõ ràng nếu hai điểm bằng hệt nhau. |
| 4 | <code>best</code> | Hiển thị bốn khóa thắng. Ba SVM đều linear_nomask, ResNet18 là nomask_seed42. |

**Output đã lưu**

```text
model         config
45       resnet18  nomask_seed42
22  svm_hog_color  linear_nomask
2       svm_color  linear_nomask
12        svm_hog  linear_nomask
```

<a id="cell-8"></a>

### Cell 8 · Lấy các dòng của cấu hình đã chọn

| Dòng | Mã nguồn | Ý nghĩa trong thí nghiệm |
|---:|---|---|
| 2 | <code>best_results = results.merge(best, on=[&quot;model&quot;, &quot;config&quot;])</code> | Inner join theo cả model và config. Nhờ vậy lấy lại từng tập đánh giá ở cả hai scheme nhưng không nối nhầm ba SVM dù tên linear_nomask trùng nhau. |

<a id="cell-10"></a>

### Cell 10 · Bảng test cùng miền

| Dòng | Mã nguồn | Ý nghĩa trong thí nghiệm |
|---:|---|---|
| 2 | <code>summary_table(best_results, split=&quot;test&quot;, scheme=&quot;mixed&quot;)</code> | Gọi hàm trình bày cho test thuộc scheme mixed. Mỗi dòng chấm trên 889 ảnh từ ba nguồn. |

**Output đã lưu**

```text
model         config       accuracy precision_macro   recall_macro  \
0       resnet18  nomask_seed42  0.884 ± 0.011   0.876 ± 0.012  0.873 ± 0.012
1      svm_color  linear_nomask  0.848 ± 0.012   0.837 ± 0.013  0.836 ± 0.012
2  svm_hog_color  linear_nomask  0.838 ± 0.012   0.825 ± 0.013  0.826 ± 0.013
3        svm_hog  linear_nomask  0.629 ± 0.016   0.606 ± 0.017  0.610 ± 0.016

        f1_macro
0  0.875 ± 0.012
1  0.835 ± 0.013
2  0.825 ± 0.013
3  0.607 ± 0.017
```

<a id="cell-11"></a>

### Cell 11 · Bảng kiểm định ngoài

| Dòng | Mã nguồn | Ý nghĩa trong thí nghiệm |
|---:|---|---|
| 2 | <code>summary_table(best_results, split=&quot;external&quot;, scheme=&quot;external&quot;)</code> | Lấy split external của scheme external. Mỗi dòng dự đoán 813 ảnh BD bằng lượt fit riêng trên hai nguồn còn lại. |

**Output đã lưu**

```text
model         config       accuracy precision_macro   recall_macro  \
0       resnet18  nomask_seed42  0.624 ± 0.017   0.621 ± 0.018  0.620 ± 0.014
1      svm_color  linear_nomask  0.327 ± 0.016   0.354 ± 0.021  0.325 ± 0.016
2  svm_hog_color  linear_nomask  0.319 ± 0.017   0.323 ± 0.020  0.315 ± 0.015
3        svm_hog  linear_nomask  0.273 ± 0.016   0.299 ± 0.044  0.266 ± 0.008

        f1_macro
0  0.592 ± 0.016
1  0.314 ± 0.016
2  0.294 ± 0.016
3  0.164 ± 0.012
```

<a id="cell-12"></a>

### Cell 12 · Xuất CSV trình bày

| Dòng | Mã nguồn | Ý nghĩa trong thí nghiệm |
|---:|---|---|
| 2 | <code>os.makedirs(OUTPUT_DIR, exist_ok=True)</code> | Tạo thư mục đầu ra nếu chưa tồn tại. Cho phép chạy lại cell khi thư mục đã có. |
| 3–4 | <code>summary_table(best_results, split=&quot;test&quot;, scheme=&quot;mixed&quot;).to_csv(f&quot;{OUTPUT_DIR}/table_test.csv&quot;, index=False)</code><br><code>summary_table(best_results, split=&quot;external&quot;, scheme=&quot;external&quot;).to_csv(f&quot;{OUTPUT_DIR}/table_external.csv&quot;, index=False)</code> | Ghi một bảng cho test mixed và một bảng cho BD, bỏ chỉ mục hàng khi xuất. Các giá trị dạng chuỗi điểm ± SD đã làm tròn. |

<a id="cell-13"></a>

### Cell 13 · Biểu đồ macro-F1 qua hai giao thức

| Dòng | Mã nguồn | Ý nghĩa trong thí nghiệm |
|---:|---|---|
| 3–4 | <code>test = best_results[(best_results.split == &quot;test&quot;) &amp; (best_results.scheme == &quot;mixed&quot;)].set_index(&quot;model&quot;)</code><br><code>ext = best_results[(best_results.split == &quot;external&quot;) &amp; (best_results.scheme == &quot;external&quot;)].set_index(&quot;model&quot;)</code> | Lọc hai tập đánh giá và dùng tên model làm chỉ mục để ghép cùng mô hình trên đồ thị. |
| 5 | <code>ext = ext.reindex(test.index)</code> | Sắp lại bảng ngoài theo thứ tự bảng test. Điều này ngăn việc ghép cột sai mô hình nếu hai thứ hạng khác nhau. |
| 7 | <code>x = range(len(test))</code> | Tạo tọa độ 0, 1, … cho các mô hình hiện có. |
| 8–9 | <code>plt.bar([i - 0.2 for i in x], test.f1_macro, 0.4, yerr=test.f1_macro_std, capsize=4, label=&quot;test (cùng miền)&quot;)</code><br><code>plt.bar([i + 0.2 for i in x], ext.f1_macro, 0.4, yerr=ext.f1_macro_std, capsize=4, label=&quot;ngoài (BananaImageBD)&quot;)</code> | Vẽ cặp cột lệch trái/phải 0,2 với độ rộng 0,4. Chiều cao là F1 gốc, thanh sai số là một SD bootstrap và capsize=4 chỉ định độ rộng đầu thanh khi vẽ. |
| 10–13 | <code>plt.xticks(list(x), test.index)</code><br><code>plt.ylabel(&quot;macro-F1&quot;)</code><br><code>plt.ylim(0, 1)</code><br><code>plt.legend()</code> | Dùng tên mô hình dưới từng cụm, đặt nhãn trục và khung F1 từ 0 đến 1, bật chú giải phân biệt hai tập. |
| 14 | <code>plt.savefig(f&quot;{OUTPUT_DIR}/compare.png&quot;, dpi=120, bbox_inches=&quot;tight&quot;)</code> | Xuất compare.png ở 120 dpi, thu gọn lề theo nội dung hình. |

<a id="cell-15"></a>

### Cell 15 · Bốn ma trận test mixed

| Dòng | Mã nguồn | Ý nghĩa trong thí nghiệm |
|---:|---|---|
| 2 | <code>fig, axes = plt.subplots(1, len(test), figsize=(4.6 * len(test), 4), squeeze=False)</code> | Tạo một hàng chứa số ô bằng số mô hình, dành khoảng rộng 4,6 inch mỗi hình. squeeze=False giữ dạng 2D nếu chỉ còn một mô hình. |
| 3–4 | <code>for ax, (model, row) in zip(axes[0], test.iterrows()):</code><br><code>plot_confusion(row.cm, f&quot;{model} &#124; {row.config}: F1 {row.f1_macro:.3f}&quot;, ax=ax)</code> | Ghép từng trục với (tên, dữ liệu) của một mô hình. Vẽ ma trận đếm kèm tên mô hình, cấu hình và F1 để tránh lẫn kết quả. |
| 5 | <code>plt.tight_layout()</code> | Căn khoảng cách các ma trận khi hiển thị trong notebook. |

<a id="cell-17"></a>

### Cell 17 · So sánh F1 từng lớp

| Dòng | Mã nguồn | Ý nghĩa trong thí nghiệm |
|---:|---|---|
| 2 | <code>test[[f&quot;f1_{c}&quot; for c in CLASS_NAMES]].round(3)</code> | Tạo tên bốn cột f1_ theo CLASS_NAMES, lấy riêng bảng test mixed rồi hiển thị ba số lẻ. Đây là F1 của từng lớp chứ không phải recall trên đường chéo. |

**Output đã lưu**

```text
f1_Unripe  f1_Half_Ripe  f1_Ripe  f1_Overripe
model
svm_color          0.933         0.729    0.778        0.899
svm_hog            0.756         0.435    0.605        0.632
svm_hog_color      0.932         0.728    0.765        0.873
resnet18           0.951         0.822    0.819        0.907
```

<a id="cell-19"></a>

### Cell 19 · Đối chiếu từng chế độ mask

| Dòng | Mã nguồn | Ý nghĩa trong thí nghiệm |
|---:|---|---|
| 3 | <code>masked = results.dropna(subset=[&quot;use_mask&quot;]) if &quot;use_mask&quot; in results else results.iloc[:0]</code> | Nếu có cột use_mask, bỏ các hàng thiếu cờ. Nếu CSV cũ thiếu hẳn cột này, trả bảng rỗng cùng cấu trúc để bỏ qua phép so. |
| 4 | <code>rows = []</code> | Tạo danh sách các cấu hình đại diện cho mỗi mô hình và chế độ. |
| 5–6 | <code>for (model, use_mask), g in masked.groupby([&quot;model&quot;, &quot;use_mask&quot;]):</code><br><code>val = g[(g.split == &quot;val&quot;) &amp; (g.scheme == &quot;mixed&quot;)].sort_values(&quot;f1_macro&quot;, ascending=False)</code> | Với từng cặp (mô hình, trạng thái mask), lọc validation mixed và sắp macro-F1 giảm dần. |
| 7–8 | <code>if val.empty:</code><br><code>continue</code> | Bỏ qua nhóm thiếu val mixed vì không có căn cứ chọn cấu hình đại diện. |
| 9–10 | <code>config = val.config.iloc[0]</code><br><code>row = {&quot;model&quot;: model, &quot;use_mask&quot;: bool(use_mask), &quot;config&quot;: config}</code> | Chọn config đứng đầu và ghi khóa mô hình, boolean mask, tên cấu hình. Đầu vào dự kiến là cờ bool đã được pandas phân tích đúng kiểu. |
| 11–13 | <code>for name, split, scheme in [(&quot;test&quot;, &quot;test&quot;, &quot;mixed&quot;), (&quot;external&quot;, &quot;external&quot;, &quot;external&quot;)]:</code><br><code>r = g[(g.config == config) &amp; (g.split == split) &amp; (g.scheme == scheme)]</code><br><code>row[name] = r.f1_macro.iloc[0] if len(r) else float(&quot;nan&quot;)</code> | Lần lượt truy điểm test mixed và BD ở đúng config. Nếu thiếu kết quả tương ứng, ghi NaN để thể hiện thiếu số liệu. |
| 14–15 | <code>rows.append(row)</code><br><code>mask_compare = pd.DataFrame(rows)</code> | Gom từng dòng đã chọn rồi chuyển thành một bảng. |
| 16–17 | <code>if len(mask_compare):</code><br><code>mask_compare.to_csv(f&quot;{OUTPUT_DIR}/mask_compare.csv&quot;, index=False)</code> | Nếu có dữ liệu, ghi mask_compare.csv ở dạng dài, vẫn còn cột config để truy ra seed. |
| 19 | <code>table = mask_compare.assign(mode=mask_compare.use_mask.map({True: &quot;mask&quot;, False: &quot;nomask&quot;}))</code> | Đổi True/False thành tên mask/nomask cho nhãn cột. |
| 20 | <code>table = table.pivot(index=&quot;model&quot;, columns=&quot;mode&quot;, values=[&quot;test&quot;, &quot;external&quot;])</code> | Chuyển bảng sang dạng mỗi mô hình một hàng, hai cấp cột gồm tập và chế độ. |
| 21–23 | <code>for split in [&quot;test&quot;, &quot;external&quot;]:</code><br><code>if {&quot;mask&quot;, &quot;nomask&quot;} &lt;= set(table[split].columns):</code><br><code>table[split, &quot;delta&quot;] = table[split, &quot;mask&quot;] - table[split, &quot;nomask&quot;]</code> | Xét từng tập, chỉ tính hiệu khi có đủ cả hai chế độ. Δ dương nghĩa là điểm của cấu hình có mask cao hơn. Với ResNet18, seed có thể khác giữa hai cấu hình đại diện. |
| 24–25 | <code>table = table.reindex(columns=[(s, m) for s in [&quot;test&quot;, &quot;external&quot;] for m in [&quot;nomask&quot;, &quot;mask&quot;, &quot;delta&quot;]</code><br><code>if (s, m) in table.columns])</code> | Sắp cột theo thứ tự không mask, có mask, chênh lệch cho test rồi external. Chỉ giữ các cột đang tồn tại. |
| 26–27 | <code>table.round(3).to_csv(f&quot;{OUTPUT_DIR}/mask_compare_table.csv&quot;)</code><br><code>display(table.round(3))</code> | Làm tròn ba số lẻ sau khi tính hiệu, ghi bảng rộng có index tên mô hình và hiển thị cùng bảng trong notebook. |

**Output đã lưu**

```text
test               external
mode          nomask   mask  delta   nomask   mask  delta
model
resnet18       0.875  0.864 -0.011    0.592  0.609  0.016
svm_color      0.835  0.774 -0.061    0.314  0.496  0.182
svm_hog        0.607  0.516 -0.091    0.164  0.212  0.048
svm_hog_color  0.825  0.767 -0.058    0.294  0.508  0.215
```
