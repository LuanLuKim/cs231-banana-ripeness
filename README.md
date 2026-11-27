# CS231 — Phân loại độ chín chuối

Ảnh một quả chuối → một trong 4 mức: `Unripe`, `Half_Ripe`, `Ripe`, `Overripe`.

| Mô hình | Đặc trưng + bộ phân loại | Notebook | Trạng thái |
|---|---|---|---|
| `svm_color` | Histogram màu RGB / HSV (66 chiều) + SVM tuyến tính / RBF | `svm_color.ipynb` | xong code |
| `hog_svm` | HOG (từng kênh R, G, B hoặc xám) + SVM tuyến tính / RBF | `hog_svm_kaggle.ipynb` | xong code |
| `resnet18` | ResNet18 tiền huấn luyện + Grad-CAM | `resnet18.ipynb` | khung (`TODO`) |

Cả 3 mô hình dùng **chung** dữ liệu đã tiền xử lý, chung cách chia, chung cách đánh giá, và lưu `results.csv`
cùng định dạng, nên gộp được thành một bảng so sánh.

## Nguồn dữ liệu

Ba dataset tham khảo từ Mendeley Data (cùng giấy phép **CC BY 4.0**). Nhóm dùng bản sao trên Kaggle để chạy,
**chỉ lấy ảnh gốc** của phần độ chín; bỏ ảnh tăng cường (augmented) và ảnh tổng hợp (synthetic).

| Tên trong code | Dataset gốc (Mendeley) | Bản trên Kaggle | Ảnh độ chín gốc | Nhãn gốc → nhãn chung |
|---|---|---|---|---|
| `BananaID` | Mutrofin, S., Fatichah, C., Yuniarti, A., & Setiawan, E. (2025). *BananaID: An image dataset of banana varieties and ripeness stages in Indonesia designed for classification* (V1). [doi:10.17632/h6n5srjjyw.1](https://data.mendeley.com/datasets/h6n5srjjyw) | `anhnguyen7508/bananaid` | 1.960 (Unripe 408, Half-ripe 488, Ripe 616, Overripe 448); 384×256 JPG, chụp DSLR ở Surabaya, Indonesia | giữ nguyên |
| `BananaImageBD` | Ferdaus, M. H., Prito, R. H., Rasel, A. A. S. R., Ahmed, M., Saykot, M. J. H., Shanta, S. S., Akter, S., Das, A. C., Islam, M. M., Hasan, M., & Ali, S. (2024). *BananaImageBD: A Comprehensive Image Dataset of Common Banana Varieties with Different Ripeness Stages in Bangladesh* (V2). [doi:10.17632/ptfscwtnyz.2](https://data.mendeley.com/datasets/ptfscwtnyz) | `anhnguyen7508/bananaimagebd` | 820 (Green 212, Semi-ripe 204, Ripe 201, Overripe 203); 256×256 JPEG, chụp điện thoại | Green → Unripe, Semi-ripe → Half_Ripe |
| `BananaRipeness_GitHub` | Chuquimarca Jimenez, L. E., Vintimilla, B., & Velastin, S. (2023). *Banana Ripeness Images Datasets* (V1). [doi:10.17632/66kjghpjgy.1](https://data.mendeley.com/datasets/66kjghpjgy/1). Trang Mendeley chỉ có metadata, ảnh lấy từ [github.com/luischuquim/BananaRipeness](https://github.com/luischuquim/BananaRipeness). | `kimlunl/bananaripeness-github` | 3.495 ảnh thật (chuối Cavendish); bỏ 161.280 ảnh tổng hợp | Class A–D → Unripe, Half_Ripe, Ripe, Overripe (**xấp xỉ**) |

Bài báo đi kèm dataset thứ 3: Chuquimarca, L. E., Vintimilla, B. X., & Velastin, S. A. (2023). Banana Ripeness Level
Classification Using a Simple CNN Model Trained with Real and Synthetic Datasets. *VISIGRAPP 2023 — VISAPP*, 536–543.
doi:10.5220/0011654600003417.

Lưu ý khi báo cáo:
- Ánh xạ nhãn giữa 3 dataset là **xấp xỉ**, nhất là Class A–D của dataset thứ 3 (`LABEL_MAP` trong `src/preprocess.py`).
- Không có ID từng quả chuối. "Chia theo nhóm" nghĩa là chia theo nhóm ảnh gần trùng (dHash), không phải theo quả.

## Cấu trúc

```
src/
  preprocess.py     thu thập → loại trùng → gom nhóm → chia tập → mask Otsu → lưu ảnh + manifest.csv
  features.py       đặc trưng màu 66 chiều (histogram 16 bin + 6 thống kê, mỗi kênh)
  evaluate.py       độ đo, std bootstrap, ma trận nhầm lẫn, định dạng results.csv chung
notebooks/
  preprocessing.ipynb    chạy 1 lần cho cả nhóm → Kaggle Dataset dùng chung
  svm_color.ipynb        histogram màu + SVM
  hog_svm_kaggle.ipynb   HOG + SVM
  resnet18.ipynb         ResNet18 + Grad-CAM (khung)
  compare.ipynb          gộp results.csv của 3 mô hình → bảng cho slide
  eda.ipynb              khám phá dữ liệu ban đầu
tests/test_pipeline.py   chạy thử cả chuỗi trên dữ liệu giả
```

Code trong `src/` chỉ là các hàm nhận tham số và trả kết quả. **Tham số ghi ở đầu mỗi notebook** (biến viết hoa),
không có file cấu hình riêng. Phần huấn luyện viết thẳng trong notebook.

## Chạy trên Kaggle

Cell đầu của mỗi notebook clone code từ GitHub (cần bật **Settings → Internet = On**):

```python
!rm -rf /tmp/code
!git clone -q --depth 1 -b simplify https://github.com/LuanLuKim/cs231-banana-ripeness.git /tmp/code
import sys
sys.path.insert(0, "/tmp/code")
```

Sửa code → push lên GitHub → chạy lại cell này là dùng code mới (cell tự xoá module cũ, không cần restart).

1. **`preprocessing.ipynb`** (1 lần cho cả nhóm): Add Input 3 dataset ở bảng trên, điền `DATASET_DIRS`, Run All.
   Save Version → tab Output → **New Dataset** (vd. `banana-preprocessed`).
2. **Notebook mô hình** (`svm_color`, `hog_svm_kaggle`, `resnet18`): Add Input = dataset ở bước 1,
   điền `DATA_DIR` = thư mục chứa `manifest.csv`, Run All, Save Version. Mỗi notebook lưu `results.csv`.
3. **`compare.ipynb`**: Add Input = output của các notebook mô hình, điền `RESULT_FILES`, Run All.

## Cách làm

**Tiền xử lý** (`src/preprocess.py`):
1. Thu thập ảnh, nhãn = tên thư mục cha (ánh xạ về 4 lớp), bỏ thư mục augmented / synthetic.
2. Loại trùng: MD5 trùng khác nhãn → bỏ cả hai; MD5 trùng cùng nhãn → giữ 1;
   dHash 256 bit khác ≤ 6 bit cùng nhãn → giữ ảnh lớn nhất; gần giống nhưng khác nhãn → chỉ ghi ra để xem tay.
3. Gom nhóm: ảnh khác ≤ 16 bit (bất kể nhãn) cùng nhóm; cả nhóm luôn nằm cùng 1 tập → không rò rỉ.
4. Chia theo nhóm, phân tầng theo (nhãn × dataset):
   - `mixed`: train ~5/7, val ~1/7, test ~1/7 trên cả 3 dataset;
   - `external`: BananaImageBD làm tập **kiểm định ngoài**, 2 dataset còn lại chia như trên;
   - 5 fold CV theo nhóm trên tập train (`cv_fold_*`) để chọn tham số.
5. Ảnh: pad vuông (lặp pixel biên) → 224×224; mask Otsu trên kênh S (HSV).

**Chọn tham số:** GridSearchCV 5 fold theo nhóm **chỉ trên tập train**, scoring macro-F1.
Cấu hình tốt nhất của mỗi mô hình chọn theo **val**, không theo test.
**Độ lệch chuẩn:** bootstrap 1000 lần trên tập đánh giá (ResNet: thêm std giữa các seed).

**`results.csv`** (mọi notebook mô hình, xem `src/evaluate.py`): 1 dòng = (mô hình, cấu hình, cách chia, tập đánh giá),
cột `model, config, scheme, split, n, accuracy, precision_macro, recall_macro, f1_macro`, các cột `*_std`,
`f1_<lớp>`, `cm` (ma trận nhầm lẫn JSON).

## Test (trên máy, dữ liệu giả)

```bash
pip install -r requirements.txt
MPLBACKEND=Agg pytest -q      # Agg: không mở cửa sổ khi vẽ hình
```

## Tài liệu tham khảo (phương pháp và code)

Code trong repo do nhóm tự viết, dựa trên notebook EDA (`notebooks/eda.ipynb`) và notebook tiền xử lý cũ của nhóm.
Các phương pháp lấy từ những nguồn sau:

| Bước | Phương pháp | Nguồn | File |
|---|---|---|---|
| Loại trùng, gom nhóm ảnh gần trùng | dHash (difference hash) 16×16 = 256 bit, khoảng cách Hamming | [3] | `src/preprocess.py` |
| Chia tập | Chia theo nhóm, phân tầng theo (nhãn × dataset); 5 fold CV trên train | [9] (`StratifiedGroupKFold`) | `src/preprocess.py` |
| Đưa ảnh về 224×224 | Pad vuông bằng lặp pixel biên + resize INTER_AREA | [10] | `src/preprocess.py` |
| Tách nền | Ngưỡng Otsu trên kênh S của HSV, mở/đóng hình thái học, giữ thành phần liên thông lớn, lấp lỗ | [1], [2], [10] | `src/preprocess.py` |
| Đặc trưng màu | Histogram từng kênh RGB / HSV + mô-men thống kê của histogram (mean, std, skewness, energy, smoothness, entropy) | [4], [2] | `src/features.py` |
| Phân loại | SVM tuyến tính / RBF; chọn tham số bằng GridSearchCV theo fold nhóm, scoring macro-F1 | [5], [9] | `notebooks/svm_color.ipynb`, `hog_svm_kaggle.ipynb` |
| Đặc trưng HOG | Histogram of Oriented Gradients | [6], [11] | `notebooks/hog_svm_kaggle.ipynb` |
| CNN | ResNet18 tiền huấn luyện ImageNet, fine-tune | [7], [13], [12] | `notebooks/resnet18.ipynb` |
| Giải thích | Grad-CAM | [8] | `notebooks/resnet18.ipynb` |
| Đánh giá | accuracy, precision / recall / F1 macro, ma trận nhầm lẫn; độ lệch chuẩn bootstrap | [14], [9] | `src/evaluate.py` |

1. Otsu, N. (1979). A threshold selection method from gray-level histograms. *IEEE Transactions on Systems, Man, and Cybernetics*, 9(1), 62–66.
2. Smith, A. R. (1978). Color gamut transform pairs. *ACM SIGGRAPH Computer Graphics*, 12(3), 12–19. (không gian màu HSV)
3. Krawetz, N. (2013). *Kind of Like That*. The Hacker Factor Blog. https://www.hackerfactor.com/blog/index.php?/archives/529-Kind-of-Like-That.html (dHash)
4. Gonzalez, R. C., & Woods, R. E. (2018). *Digital Image Processing* (4th ed.). Pearson. (mô tả kết cấu bằng mô-men thống kê của histogram)
5. Cortes, C., & Vapnik, V. (1995). Support-vector networks. *Machine Learning*, 20(3), 273–297.
6. Dalal, N., & Triggs, B. (2005). Histograms of oriented gradients for human detection. *CVPR 2005*, 886–893.
7. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *CVPR 2016*, 770–778.
8. Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *ICCV 2017*, 618–626.
9. Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
10. Bradski, G. (2000). The OpenCV Library. *Dr. Dobb's Journal of Software Tools*.
11. van der Walt, S., et al. (2014). scikit-image: image processing in Python. *PeerJ*, 2, e453.
12. Paszke, A., et al. (2019). PyTorch: An imperative style, high-performance deep learning library. *NeurIPS 2019*. (PyTorch, torchvision)
13. Deng, J., Dong, W., Socher, R., Li, L.-J., Li, K., & Fei-Fei, L. (2009). ImageNet: A large-scale hierarchical image database. *CVPR 2009*.
14. Efron, B., & Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.
