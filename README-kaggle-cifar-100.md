# [IEEE TIP 2025]🎉 AdaAugment

This is the implementation of "AdaAugment: A Tuning-Free and Adaptive Approach to Enhance Data Augmentation".

## Requirements

!pip install git+https://github.com/ildoonet/pytorch-gradual-warmup-lr.git

## Updates

- 2024/11/27: Initial release
- 2026/12/14: run in kaggle with python v3.13

## Datasets

[CIFAR-10]: https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz
[CIFAR-100]: https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz
[CIFAR home page]: https://www.cs.toronto.edu/~kriz/cifar.html

The datasets can be directly downloaded at [CIFAR-10] and [CIFAR-100].

For further information, please check [CIFAR home page].

## Step get code and run in Kaggle cho dữ liệu CIFAR-100

### GD1: Chuẩn bị Kaggle: create -> notebook -> Setting -> Accelerator -> GPT T4x2

### GD1: Thiết lập 3 ô code (Cells) chuẩn trong Notebook với tập dữ liệu CIFAR100

#### Cell 1: Kéo mã nguồn từ GitHub và cài thư viện pytorch-gradual-warmup-lr

```bash
%cd /kaggle/working
!rm -rf adaAugment-spatial
!git clone https://github.com/TuanLeGV/adaAugment-spatial.git
%cd adaAugment-spatial

# Cài đặt thư viện warmup scheduler còn thiếu
!pip install -q git+https://github.com/ildoonet/pytorch-gradual-warmup-lr.git

```

#### Cell 2: Tải dữ liệu CIFAR-10 và kiểm tra nhanh tích hợp 17 phép biến đổi

```bash
# Tải và giải nén CIFAR-100 vào ./data
!python -c "import torchvision; torchvision.datasets.CIFAR100(root='./data', train=True, download=True)"

# Kiểm tra cấu hình 300 epochs và xác nhận kịch bản spatial_full nạp đủ 17 phép
!cat confs/resnet18.yaml
!AUG_SPACE=spatial_full python -c "import organize_transform as ot; ot.make_magnitude_transform(0.5, 0); from augmentation import adaaugment; print('Số phép biến đổi đã nạp:', adaaugment.num_augmentations())"

```

#### Cell 3: Lệnh chạy huấn luyện Kịch bản,copy lần lượt từng kịch bản vào cell 3 để chạy

```bash
# Exp 1: Baseline (14 phép biến đổi gốc, không kẹp Mag)
!AUG_SPACE=standard AUG_MAG_MIN=0.0 AUG_MAG_MAX=1.0 python train.py --conf confs/resnet18.yaml --dataset CIFAR100 --dataset_path ./data/cifar-100-python --cutout_length 0 --gpus 0 | tee /kaggle/working/exp1_baseline_cifar100.txt

# Exp 2: Baseline + Continuous Cutout động
!AUG_SPACE=spatial_cutout AUG_MAG_MIN=0.45 AUG_MAG_MAX=0.75 python train.py --conf confs/resnet18.yaml --dataset CIFAR100 --dataset_path ./data/cifar-100-python --cutout_length 0 --gpus 0 | tee /kaggle/working/exp2_cutout_cifar100.txt

# Exp 3: Baseline + Continuous GridMask động
!AUG_SPACE=spatial_gridmask AUG_MAG_MIN=0.45 AUG_MAG_MAX=0.75 python train.py --conf confs/resnet18.yaml --dataset CIFAR100 --dataset_path ./data/cifar-100-python- --cutout_length 0 --gpus 0 | tee /kaggle/working/exp3_gridmask_cifar100.txt

# Exp 4: Baseline + Continuous Hide-and-Seek (HaS) động
!AUG_SPACE=spatial_has AUG_MAG_MIN=0.45 AUG_MAG_MAX=0.75 python train.py --conf confs/resnet18.yaml --dataset CIFAR100 --dataset_path ./data/cifar-100-python --cutout_length 0 --gpus 0 | tee /kaggle/working/exp4_haS_cifar100.txt


# Exp 5: Baseline + Full Spatial (hỗn hợp Cutout + GridMask + HaS động)
!AUG_SPACE=spatial_full AUG_MAG_MIN=0.45 AUG_MAG_MAX=0.75 python train.py --conf confs/resnet18.yaml --dataset CIFAR100 --dataset_path ./data/cifar-100-python --cutout_length 0 --gpus 0 | tee /kaggle/working/exp5_spatial_full_cifar100.txt


```

### GD2:Chạy kiểm tra nhanh (Smoke Test) trước khi kích hoạt chạy ngầm 300 epochs

#### Chạy thử Cell 1 và Cell 2 trước, kiểm tra output epoch: 300, Số phép biến đổi đã nạp: 17

#### Chạy thử 2 epoch để test source code và data

```bash
!mkdir -p ./data
!sed -i 's/epoch: 300/epoch: 2/g’ confs/resnet18.yaml
!cat confs/resnet18.yaml

!AUG_SPACE=spatial_full AUG_MAG_MIN=0.45 AUG_MAG_MAX=0.75 python train.py --conf confs/resnet18.yaml --dataset CIFAR100 --dataset_path ./data/cifar-100-python --cutout_length 0 --gpus 0 | tee /kaggle/working/exp5_spatial_full_cifar100.txt

```

### GD3: Kích hoạt chạy ngầm. Sau khi chạy GD2 xong thì xoá ô code đã chạy của GD2 để đảm bảo trên kaggle chỉ còn code 3 cell của GD1

```+ Nhấn nút Stop Session ở góc trên bên phải (cạnh chữ GPU) để giải phóng tài nguyên phiên tương tác.
  + Nhấn nút Save Version ở góc trên cùng bên phải màn hình.
  + Trong hộp thoại bật lên, tại mục Version Type, chọn Save & Run All (Commit).
  + Đặt tên phiên bản là Exp4_Proposed_Spatial_xx_300epochs_Vyy rồi nhấn Save.
  + Kiểm tra: Góc dưới cùng bên trái xuất hiện thanh trạng thái hiển thị biểu tượng vòng xoay đang chạy. Lúc này bạn có thể đóng trình duyệt và tắt máy MacBook; sau khoảng 50–75 phút, mở lại mục Output của phiên bản này để tải tệp exp4_spatial_full.txt về

```

Config files are in the folder ./confs/. You can also **add other parameters** according to your needs.

## Acknowledge

Part of our implementation is adopted from the [TrivialAugment](https://github.com/automl/trivialaugment) repositories.

## Citation

If you find this repository useful in your research, please cite our paper:

```
@article{yang2024adaaugment,
  title={AdaAugment: A Tuning-Free and Adaptive Approach to Enhance Data Augmentation},
  author={Yang, Suorong and Li, Peijia and Xiong, Xin and Shen, Furao and Zhao, Jian},
  journal={arXiv preprint arXiv:2405.11467},
  year={2024}
```
