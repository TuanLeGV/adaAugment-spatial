import os
import numpy as np
import torchvision.transforms as transforms
from Network import *
from augmentation.cutout import Cutout
from augmentation import adaaugment, trivialaugment

#################start-Tuan-####
# Đọc kịch bản thực nghiệm từ biến môi trường AUG_SPACE (mặc định: 'standard')
# Các giá trị hỗ trợ: 'standard', 'spatial_cutout', 'spatial_gridmask', 'spatial_full'
AUG_SPACE = os.environ.get('AUG_SPACE', 'standard')
#################end-Tuan-####

def make_magnitude_transform(magnitude, cutout_length):
    adaaugment.set_augmentation_space(augmentation_space=AUG_SPACE, num_strengths=30)
    transform_list = [
        transforms.ToPILImage(),
        adaaugment.AdaAugment(M=magnitude),
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[x / 255.0 for x in [125.3, 123.0, 113.9]],
                             std=[x / 255.0 for x in [63.0, 62.1, 66.7]]),
    ]
    # Chỉ gắn thêm Cutout cố định ở cuối cho baseline ('standard'),
    # tránh xóa ảnh 2 lần (double-erasing) ở các kịch bản spatial_*
    use_extra_cutout = (AUG_SPACE == 'standard') or (os.environ.get('FORCE_EXTRA_CUTOUT', '0') == '1')
    if cutout_length > 0 and use_extra_cutout:
        transform_list.append(Cutout(1, cutout_length))
    return transforms.Compose(transform_list)

def make_transform(dataset, length=8):
    if dataset == 'cifar10' or dataset == 'cifar100':
        TAugment = trivialaugment.TrivialAugment()
        trivialaugment.set_augmentation_space(augmentation_space='standard', num_strengths=30)
        transform_list = [
            transforms.ToPILImage(),
            TAugment,
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[x / 255.0 for x in [125.3, 123.0, 113.9]],
                                 std=[x / 255.0 for x in [63.0, 62.1, 66.7]]),
        ]
        if length > 0:
            transform_list.append(Cutout(1, length))
        transform = transforms.Compose(transform_list)

        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[x / 255.0 for x in [125.3, 123.0, 113.9]],
                                 std=[x / 255.0 for x in [63.0, 62.1, 66.7]])
        ])
    return transform, transform_test
            
            