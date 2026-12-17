import os
import numpy as np
import torchvision.transforms as transforms
from Network import *
from augmentation.cutout import Cutout
from augmentation import adaaugment, trivialaugment

################# start-Tuan- ####
# Các giá trị hỗ trợ: 'standard', 'spatial_cutout', 'spatial_gridmask', 'spatial_has', 'spatial_full'
AUG_SPACE = os.environ.get('AUG_SPACE', 'standard')
################# end-Tuan- ####


def make_magnitude_transform(magnitude, cutout_length):
    adaaugment.set_augmentation_space(augmentation_space=AUG_SPACE, num_strengths=30)
    transform_list = [
        transforms.ToPILImage(),
        adaaugment.AdaAugment(M=magnitude),
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
    ]

    # Với các kịch bản spatial_*, thay thế Cutout cố định bằng 1 phép xóa động trên 100% ảnh
    if AUG_SPACE in adaaugment.SPATIAL_OPS:
        transform_list.append(adaaugment.SpatialErasing(AUG_SPACE, M=magnitude))

    transform_list.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=[x / 255.0 for x in [125.3, 123.0, 113.9]],
                             std=[x / 255.0 for x in [63.0, 62.1, 66.7]]),
    ])

    # Baseline ('standard') giữ nguyên Cutout cố định ở cuối như bài báo gốc
    if AUG_SPACE not in adaaugment.SPATIAL_OPS and cutout_length > 0:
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