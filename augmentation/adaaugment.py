import numpy as np
import re
from PIL import ImageOps, ImageEnhance, ImageFilter, Image, ImageDraw
import random
from dataclasses import dataclass, field
from typing import Union
import os


@dataclass(frozen=True)
class MinMax:
    min: Union[float, int]
    max: Union[float, int]


@dataclass
class MinMaxVals:
    shear: MinMax = MinMax(.0, .3)
    translate: MinMax = MinMax(0, 10)  # different from uniaug: MinMax(0,14.4)
    rotate: MinMax = MinMax(0, 30)
    solarize: MinMax = MinMax(0, 256)
    posterize: MinMax = MinMax(0, 4)  # different from uniaug: MinMax(4,8)
    enhancer: MinMax = MinMax(.1, 1.9)
    cutout: MinMax = MinMax(.0, .2)




def float_parameter(level, maxval):
    """Helper function to scale `val` between 0 and maxval .

  Args:
    level: Level of the operation that will be between [0, `PARAMETER_MAX`].
    maxval: Maximum value that the operation can have. This will be scaled
      to level/PARAMETER_MAX.

  Returns:
    A float that results from scaling `maxval` according to `level`.
  """
    return float(level) * maxval / PARAMETER_MAX


def int_parameter(level, maxval):
    """Helper function to scale `val` between 0 and maxval .

  Args:
    level: Level of the operation that will be between [0, `PARAMETER_MAX`].
    maxval: Maximum value that the operation can have. This will be scaled
      to level/PARAMETER_MAX.

  Returns:
    An int that results from scaling `maxval` according to `level`.
  """
    return int(level * maxval / PARAMETER_MAX)


class TransformFunction(object):
    """Wraps the Transform function for pretty printing options."""

    def __init__(self, func, name):
        self.f = func
        self.name = name

    def __repr__(self):
        return '<' + self.name + '>'

    def __call__(self, pil_img):
        return self.f(pil_img)


class TransformT(object):
    """Each instance of this class represents a specific transform."""

    def __init__(self, name, xform_fn):
        self.name = name
        self.xform = xform_fn

    def __repr__(self):
        return '<' + self.name + '>'

    def pil_transformer(self, probability, level):
        def return_function(im):
            if random.random() < probability:
                im = self.xform(im, level)
            return im

        name = self.name + '({:.1f},{})'.format(probability, level)
        return TransformFunction(return_function, name)


################## Transform Functions ##################
identity = TransformT('identity', lambda pil_img, level: pil_img)
flip_lr = TransformT(
    'FlipLR',
    lambda pil_img, level: pil_img.transpose(Image.FLIP_LEFT_RIGHT))
flip_ud = TransformT(
    'FlipUD',
    lambda pil_img, level: pil_img.transpose(Image.FLIP_TOP_BOTTOM))
# pylint:disable=g-long-lambda
auto_contrast = TransformT(
    'AutoContrast',
    lambda pil_img, level: ImageOps.autocontrast(
        pil_img))
equalize = TransformT(
    'Equalize',
    lambda pil_img, level: ImageOps.equalize(
        pil_img))
invert = TransformT(
    'Invert',
    lambda pil_img, level: ImageOps.invert(
        pil_img))
# pylint:enable=g-long-lambda
blur = TransformT(
    'Blur', lambda pil_img, level: pil_img.filter(ImageFilter.BLUR))
smooth = TransformT(
    'Smooth',
    lambda pil_img, level: pil_img.filter(ImageFilter.SMOOTH))


def _rotate_impl(pil_img, level):
    """Rotates `pil_img` from -30 to 30 degrees depending on `level`."""
    degrees = int_parameter(level, min_max_vals.rotate.max)
    if random.random() > 0.5:
        degrees = -degrees
    return pil_img.rotate(degrees)


rotate = TransformT('Rotate', _rotate_impl)


def _posterize_impl(pil_img, level):
    """Applies PIL Posterize to `pil_img`."""
    level = int_parameter(level, min_max_vals.posterize.max - min_max_vals.posterize.min)
    bits = max(1, min(8, int(round(min_max_vals.posterize.max - level))))
    return ImageOps.posterize(pil_img, bits)


posterize = TransformT('Posterize', _posterize_impl)


def _shear_x_impl(pil_img, level):
    """Applies PIL ShearX to `pil_img`.

  The ShearX operation shears the image along the horizontal axis with `level`
  magnitude.

  Args:
    pil_img: Image in PIL object.
    level: Strength of the operation specified as an Integer from
      [0, `PARAMETER_MAX`].

  Returns:
    A PIL Image that has had ShearX applied to it.
  """
    level = float_parameter(level, min_max_vals.shear.max)
    if random.random() > 0.5:
        level = -level
    return pil_img.transform(pil_img.size, Image.AFFINE, (1, level, 0, 0, 1, 0))


shear_x = TransformT('ShearX', _shear_x_impl)


def _shear_y_impl(pil_img, level):
    """Applies PIL ShearY to `pil_img`.

  The ShearY operation shears the image along the vertical axis with `level`
  magnitude.

  Args:
    pil_img: Image in PIL object.
    level: Strength of the operation specified as an Integer from
      [0, `PARAMETER_MAX`].

  Returns:
    A PIL Image that has had ShearX applied to it.
  """
    level = float_parameter(level, min_max_vals.shear.max)
    if random.random() > 0.5:
        level = -level
    return pil_img.transform(pil_img.size, Image.AFFINE, (1, 0, 0, level, 1, 0))


shear_y = TransformT('ShearY', _shear_y_impl)


def _translate_x_impl(pil_img, level):
    """Applies PIL TranslateX to `pil_img`.

  Translate the image in the horizontal direction by `level`
  number of pixels.

  Args:
    pil_img: Image in PIL object.
    level: Strength of the operation specified as an Integer from
      [0, `PARAMETER_MAX`].

  Returns:
    A PIL Image that has had TranslateX applied to it.
  """
    level = int_parameter(level, min_max_vals.translate.max)
    if random.random() > 0.5:
        level = -level
    return pil_img.transform(pil_img.size, Image.AFFINE, (1, 0, level, 0, 1, 0))


translate_x = TransformT('TranslateX', _translate_x_impl)


def _translate_y_impl(pil_img, level):
    """Applies PIL TranslateY to `pil_img`.

  Translate the image in the vertical direction by `level`
  number of pixels.

  Args:
    pil_img: Image in PIL object.
    level: Strength of the operation specified as an Integer from
      [0, `PARAMETER_MAX`].

  Returns:
    A PIL Image that has had TranslateY applied to it.
  """
    level = int_parameter(level, min_max_vals.translate.max)
    if random.random() > 0.5:
        level = -level
    return pil_img.transform(pil_img.size, Image.AFFINE, (1, 0, 0, 0, 1, level))


translate_y = TransformT('TranslateY', _translate_y_impl)


def _crop_impl(pil_img, level, interpolation=Image.BILINEAR):
    """Applies a crop to `pil_img` with the size depending on the `level`."""
    level = int_parameter(level, 10)
    w = pil_img.width
    h = pil_img.height
    cropped = pil_img.crop((level, level, w - level, h - level))
    resized = cropped.resize((w, h), interpolation)
    return resized


crop_bilinear = TransformT('CropBilinear', _crop_impl)


def _solarize_impl(pil_img, level):
    """Applies PIL Solarize to `pil_img`.

  Translate the image in the vertical direction by `level`
  number of pixels.

  Args:
    pil_img: Image in PIL object.
    level: Strength of the operation specified as an Integer from
      [0, `PARAMETER_MAX`].

  Returns:
    A PIL Image that has had Solarize applied to it.
  """
    level = int_parameter(level, min_max_vals.solarize.max)
    return ImageOps.solarize(pil_img, 256 - level)


solarize = TransformT('Solarize', _solarize_impl)


def _enhancer_impl(enhancer, minimum=None, maximum=None):
    """Sets level to be between 0.1 and 1.8 for ImageEnhance transforms of PIL."""

    def impl(pil_img, level):
        mini = min_max_vals.enhancer.min if minimum is None else minimum
        maxi = min_max_vals.enhancer.max if maximum is None else maximum
        v = float_parameter(level, maxi - mini) + mini  # going to 0 just destroys it
        return enhancer(pil_img).enhance(v)

    return impl


color = TransformT('Color', _enhancer_impl(ImageEnhance.Color))
ohl_color = TransformT('Color', _enhancer_impl(ImageEnhance.Color, .3, .9))
contrast = TransformT('Contrast', _enhancer_impl(ImageEnhance.Contrast))
brightness = TransformT('Brightness', _enhancer_impl(
    ImageEnhance.Brightness))
sharpness = TransformT('Sharpness', _enhancer_impl(ImageEnhance.Sharpness))
contour = TransformT(
    'Contour', lambda pil_img, level: pil_img.filter(ImageFilter.CONTOUR))
detail = TransformT(
    'Detail', lambda pil_img, level: pil_img.filter(ImageFilter.DETAIL))
edge_enhance = TransformT(
    'EdgeEnhance', lambda pil_img, level: pil_img.filter(ImageFilter.EDGE_ENHANCE))
sharpen = TransformT(
    'Sharpen', (lambda pil_img, level: pil_img.filter(ImageFilter.SHARPEN)))
max_ = TransformT(
    'Max', lambda pil_img, level: pil_img.filter(ImageFilter.MaxFilter))
min_ = TransformT(
    'Min', lambda pil_img, level: pil_img.filter(ImageFilter.MinFilter))
median = TransformT(
    'Median', lambda pil_img, level: pil_img.filter(ImageFilter.MedianFilter))
gaussian = TransformT(
    'Gaussian', lambda pil_img, level: pil_img.filter(ImageFilter.GaussianBlur))



def _mirrored_enhancer_impl(enhancer, minimum=None, maximum=None):
    """Sets level to be between 0.1 and 1.8 for ImageEnhance transforms of PIL."""

    def impl(pil_img, level):
        mini = min_max_vals.enhancer.min if minimum is None else minimum
        maxi = min_max_vals.enhancer.max if maximum is None else maximum
        assert mini == 0., "This enhancer is used with a strength space that is mirrored around one."
        v = float_parameter(level, maxi - mini) + mini  # going to 0 just destroys it
        if random.random() < .5:
            v = -v
        return enhancer(pil_img).enhance(1. + v)

    return impl


mirrored_color = TransformT('Color', _mirrored_enhancer_impl(ImageEnhance.Color))
mirrored_contrast = TransformT('Contrast', _mirrored_enhancer_impl(ImageEnhance.Contrast))
mirrored_brightness = TransformT('Brightness', _mirrored_enhancer_impl(
    ImageEnhance.Brightness))
mirrored_sharpness = TransformT('Sharpness', _mirrored_enhancer_impl(ImageEnhance.Sharpness))


def CutoutDefault(img, v):  # [0, 60] => percentage: [0, 0.2]
    # assert 0 <= v <= 20
    if v <= 0:
        return img
    w, h = img.size
    x0 = np.random.uniform(w)
    y0 = np.random.uniform(h)

    x0 = int(max(0, x0 - v / 2.))
    y0 = int(max(0, y0 - v / 2.))
    x1 = min(w, x0 + v)
    y1 = min(h, y0 + v)

    xy = (x0, y0, x1, y1)
    color = (0, 0, 0)
    img = img.copy()
    ImageDraw.Draw(img).rectangle(xy, color)
    return img


cutout = TransformT('Cutout',
                    lambda img, l: CutoutDefault(img, int_parameter(l, img.size[0] * min_max_vals.cutout.max)))

# Màu trung bình CIFAR-10 (khớp với Normalize trong organize_transform.py)
CIFAR10_FILL_COLOR = (125, 123, 114)


def _get_fill_color(pil_img):
    if pil_img.mode == 'RGB':
        return CIFAR10_FILL_COLOR
    return 0


def _continuous_cutout_impl(pil_img, level, alpha=0.5):
    """
    Continuous Cutout: S_erase = alpha * m * (W * H), m = level / PARAMETER_MAX.
    """
    m = float_parameter(level, 1.0)
    if m <= 0.0:
        return pil_img
    w, h = pil_img.size
    cut_ratio = np.sqrt(alpha * m)
    cut_w = int(round(w * cut_ratio))
    cut_h = int(round(h * cut_ratio))
    if cut_w <= 0 or cut_h <= 0:
        return pil_img

    cx = np.random.randint(0, w)
    cy = np.random.randint(0, h)
    x0 = max(0, cx - cut_w // 2)
    y0 = max(0, cy - cut_h // 2)
    x1 = min(w, x0 + cut_w)
    y1 = min(h, y0 + cut_h)

    img = pil_img.copy()
    ImageDraw.Draw(img).rectangle((x0, y0, x1, y1), fill=_get_fill_color(img))
    return img


continuous_cutout = TransformT('ContinuousCutout', _continuous_cutout_impl)


def _continuous_gridmask_impl(pil_img, level, beta=0.6):
    """
    Continuous GridMask: mật độ che phủ lưới r = beta * m, chu kỳ d phù hợp ảnh 32x32.
    """
    m = float_parameter(level, 1.0)
    if m <= 0.0:
        return pil_img
    w, h = pil_img.size
    d_min = max(4, min(w, h) // 6)
    d_max = max(d_min + 1, min(w, h) // 2)
    d = np.random.randint(d_min, d_max)
    r = beta * m
    l_mask = int(round(d * r))
    if l_mask <= 0:
        return pil_img

    delta_x = np.random.randint(0, d)
    delta_y = np.random.randint(0, d)

    mask = np.ones((h, w), dtype=bool)
    for y in range(-d + delta_y, h, d):
        for x in range(-d + delta_x, w, d):
            y0, y1 = max(0, y), min(h, y + l_mask)
            x0, x1 = max(0, x), min(w, x + l_mask)
            if y1 > y0 and x1 > x0:
                mask[y0:y1, x0:x1] = False

    img_np = np.array(pil_img).copy()
    fill_val = np.array(_get_fill_color(pil_img), dtype=img_np.dtype)
    if img_np.ndim == 3:
        img_np[~mask] = fill_val
    else:
        img_np[~mask] = 0
    return Image.fromarray(img_np)


continuous_gridmask = TransformT('ContinuousGridMask', _continuous_gridmask_impl)


def _continuous_has_impl(pil_img, level, grid_size=4, gamma=0.5):
    """
    Continuous Hide-and-Seek (HaS): chia lưới SxS, xác suất ẩn mỗi ô p_hide = gamma * m.
    """
    m = float_parameter(level, 1.0)
    if m <= 0.0:
        return pil_img
    p_hide = gamma * m
    w, h = pil_img.size
    cell_w = w / grid_size
    cell_h = h / grid_size

    img = pil_img.copy()
    draw = ImageDraw.Draw(img)
    fill_col = _get_fill_color(img)
    for i in range(grid_size):
        for j in range(grid_size):
            if random.random() < p_hide:
                x0 = int(round(i * cell_w))
                y0 = int(round(j * cell_h))
                x1 = int(round((i + 1) * cell_w))
                y1 = int(round((j + 1) * cell_h))
                draw.rectangle((x0, y0, x1, y1), fill=fill_col)
    return img


continuous_has = TransformT('ContinuousHaS', _continuous_has_impl)

################# end-Tuan- ##############################################################

blend_images = None


def blend(img1, v):
    if blend_images is None:
        print("please set google_transformations.blend_images before using the enlarged_randaug search space.")
    i = np.random.choice(len(blend_images))
    img2 = blend_images[i]
    m = float_parameter(v, .4)
    return Image.blend(img1, img2, m)


sample_pairing = TransformT('SamplePairing', blend)

################# start-Tuan- ####
BASE_14_TRANSFORMS = [
    identity,
    auto_contrast,
    equalize,
    rotate,
    solarize,
    color,
    posterize,
    contrast,
    brightness,
    sharpness,
    shear_x,
    shear_y,
    translate_x,
    translate_y
]

SPATIAL_OPS = {
    'spatial_cutout': [continuous_cutout],
    'spatial_gridmask': [continuous_gridmask],
    'spatial_has': [continuous_has],
    'spatial_full': [continuous_cutout, continuous_gridmask, continuous_has],
}


def set_augmentation_space(augmentation_space, num_strengths, custom_augmentation_space_augs=None):
    global ALL_TRANSFORMS, min_max_vals, PARAMETER_MAX
    assert num_strengths > 0
    PARAMETER_MAX = num_strengths - 1
    min_max_vals = MinMaxVals()

    # Kiểm tra tên không gian hợp lệ; AdaAugment luôn lấy mẫu từ 14 phép gốc
    if augmentation_space not in SPATIAL_OPS and 'standard' not in augmentation_space:
        raise ValueError(f"Unknown search space {augmentation_space}")
    ALL_TRANSFORMS = list(BASE_14_TRANSFORMS)


set_augmentation_space('fixed_standard', 31)
################# end-Tuan- ####


def apply_augmentation(aug_idx, m, img):
    return ALL_TRANSFORMS[aug_idx].pil_transformer(1., m)(img)


def num_augmentations():
    return len(ALL_TRANSFORMS)

#################Start-Tuan-####
class AdaAugment:
    def __init__(self, M):
        # mag_min = float(os.environ.get('AUG_MAG_MIN', 0.0))
        # mag_max = float(os.environ.get('AUG_MAG_MAX', 1.0))
        # M_eff = max(mag_min, min(mag_max, M))
        mag_min = 0.0
        mag_max = 1.0
        M_eff = max(mag_min, min(mag_max, M))

        self.op = random.choices(ALL_TRANSFORMS, k=1)[0]
        self.level = min(int(PARAMETER_MAX * M) + 1, PARAMETER_MAX)

    def __call__(self, img):
        img = self.op.pil_transformer(1., self.level)(img)
        return img

class SpatialErasing:
    """
    Áp dụng đúng 1 phép xóa không gian động lên 100% ảnh (chạy trên ảnh PIL trước ToTensor).
    """
    def __init__(self, space, M):
        self.ops = SPATIAL_OPS[space]
        mag_min = float(os.environ.get('AUG_MAG_MIN', 0.0))
        mag_max = float(os.environ.get('AUG_MAG_MAX', 1.0))
        M_eff = max(mag_min, min(mag_max, M))
        self.level = min(int(PARAMETER_MAX * M_eff) + 1, PARAMETER_MAX)

    def __call__(self, img):
        op = random.choice(self.ops)
        return op.pil_transformer(1., self.level)(img)    
#################end-Tuan-####
    