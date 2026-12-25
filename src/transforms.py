from __future__ import annotations
import torch
from torchvision.transforms import v2
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

def build_dinov3_transform(*, train: bool, resize_size: int=256, crop_size: int | None=None, augmentation: str='minimal', random_resized_crop_scale: tuple[float, float]=(0.7, 1.0), horizontal_flip_probability: float=0.5, color_jitter: float=0.3, grayscale_probability: float=0.1) -> v2.Compose:
    return _build_transform(train=train, resize_size=resize_size, crop_size=crop_size, augmentation=augmentation, random_resized_crop_scale=random_resized_crop_scale, horizontal_flip_probability=horizontal_flip_probability, color_jitter=color_jitter, grayscale_probability=grayscale_probability, normalize=True)

def build_cradio_transform(*, train: bool, resize_size: int=512, crop_size: int | None=None, augmentation: str='minimal', random_resized_crop_scale: tuple[float, float]=(0.7, 1.0), horizontal_flip_probability: float=0.5, color_jitter: float=0.3, grayscale_probability: float=0.1) -> v2.Compose:
    """Return RGB float tensors in [0,1] for RADIO's internal conditioner."""
    output_size = crop_size or resize_size
    if output_size % 16 != 0:
        raise ValueError('C-RADIOv3-B input dimensions must be multiples of 16')
    return _build_transform(train=train, resize_size=resize_size, crop_size=crop_size, augmentation=augmentation, random_resized_crop_scale=random_resized_crop_scale, horizontal_flip_probability=horizontal_flip_probability, color_jitter=color_jitter, grayscale_probability=grayscale_probability, normalize=False)

def build_backbone_transform(*, family: str, **kwargs) -> v2.Compose:
    if family == 'dinov3':
        return build_dinov3_transform(**kwargs)
    if family == 'cradio_v3':
        return build_cradio_transform(**kwargs)
    raise ValueError(f'Unsupported transform backbone family: {family}')

def _build_transform(*, train: bool, resize_size: int, crop_size: int | None, augmentation: str, random_resized_crop_scale: tuple[float, float], horizontal_flip_probability: float, color_jitter: float, grayscale_probability: float, normalize: bool) -> v2.Compose:
    if augmentation not in {'minimal', 'domainbed'}:
        raise ValueError(f'Unsupported augmentation protocol: {augmentation}')
    output_size = crop_size or resize_size
    transforms = [v2.ToImage()]
    if train and augmentation == 'domainbed':
        transforms.extend([v2.RandomResizedCrop((output_size, output_size), scale=random_resized_crop_scale, antialias=True), v2.RandomHorizontalFlip(p=horizontal_flip_probability), v2.ColorJitter(brightness=color_jitter, contrast=color_jitter, saturation=color_jitter, hue=color_jitter), v2.RandomGrayscale(p=grayscale_probability)])
    elif crop_size is not None:
        transforms.extend([v2.Resize(resize_size, antialias=True), v2.CenterCrop((crop_size, crop_size))])
    else:
        transforms.append(v2.Resize((resize_size, resize_size), antialias=True))
    transforms.append(v2.ToDtype(torch.float32, scale=True))
    if normalize:
        transforms.append(v2.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD))
    return v2.Compose(transforms)
