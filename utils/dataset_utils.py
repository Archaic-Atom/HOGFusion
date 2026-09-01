import json
import os
import random
import warnings
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from utils.image_utils import random_augmentation


_IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')
_REQUIRED_IMAGE_FIELDS = (
    'degraded_visible_image',
    'degraded_infrared_image',
    'clean_visible_image',
    'clean_infrared_image',
)


class DroneVehicleDataset(Dataset):
    """Paired degraded/clean infrared-visible DroneVehicle dataset.

    Expected layout::

        DroneVehicle/
            clean/{train,val,test}/{visible,infrared}/
            degraded/{train,val,test}/{visible,infrared}/
            degraded/{split}/{split}_protocol.json

    Visible images are returned as RGB tensors. Infrared images are returned as
    single-channel tensors. Every crop and augmentation is applied identically
    to all four paired images.
    """

    def __init__(
        self,
        data_root,
        split,
        patch_size=None,
        augment=False,
        protocol_path=None,
    ):
        super().__init__()
        if split not in {'train', 'val', 'test'}:
            raise ValueError(f'Unsupported split: {split}')

        self.data_root = Path(data_root).expanduser().resolve()
        self.split = split
        self.patch_size = patch_size
        self.augment = augment

        if protocol_path:
            protocol = Path(protocol_path).expanduser()
            if not protocol.is_absolute():
                protocol = self.data_root / protocol
        else:
            protocol = self.data_root / 'degraded' / split / f'{split}_protocol.json'
        self.protocol_path = protocol.resolve()

        if not self.protocol_path.is_file():
            raise FileNotFoundError(f'Protocol JSON not found: {self.protocol_path}')

        with self.protocol_path.open('r', encoding='utf-8') as file:
            records = json.load(file)
        if not isinstance(records, list):
            raise TypeError(f'Protocol must be a JSON list: {self.protocol_path}')

        self.samples = []
        missing = []
        for record in records:
            try:
                sample = self._build_sample(record)
            except (KeyError, FileNotFoundError, ValueError) as error:
                missing.append(str(error))
                continue
            self.samples.append(sample)

        if missing:
            preview = '\n  '.join(missing[:5])
            warnings.warn(
                f'{len(missing)} invalid or unavailable protocol entries were skipped '
                f'from {self.protocol_path}. First entries:\n  {preview}',
                RuntimeWarning,
            )
        if not self.samples:
            raise RuntimeError(
                f'No valid paired samples were found for split={split} under {self.data_root}'
            )

        print(
            f'DroneVehicle {split}: {len(self.samples)} valid pairs '
            f'from {self.protocol_path}'
        )

    def _build_sample(self, record):
        if not isinstance(record, dict):
            raise ValueError('Protocol entry is not a JSON object')
        image_id = str(record['image_id'])

        paths = {
            field: self._resolve_image_path(record, field, image_id)
            for field in _REQUIRED_IMAGE_FIELDS
        }
        return {
            'image_id': image_id,
            'visible_degradation': record.get('visible_degradation', ''),
            'infrared_degradation': record.get('infrared_degradation', ''),
            'constraint': record.get('constraint', record.get('coupling_rule', 'none')),
            'seed': record.get('seed'),
            **paths,
        }

    def _resolve_image_path(self, record, field, image_id):
        raw_path = record.get(field)
        if raw_path:
            candidate = Path(raw_path)
            if not candidate.is_absolute():
                candidate = self.data_root / candidate
            if candidate.is_file() and record.get('split', self.split) == self.split:
                return candidate.resolve()

        domain = 'clean' if field.startswith('clean_') else 'degraded'
        modality = 'visible' if 'visible' in field else 'infrared'
        directory = self.data_root / domain / self.split / modality

        preferred_suffix = Path(raw_path).suffix.lower() if raw_path else ''
        suffixes = ([preferred_suffix] if preferred_suffix else []) + list(_IMAGE_EXTENSIONS)
        checked = set()
        for suffix in suffixes:
            if not suffix or suffix in checked:
                continue
            checked.add(suffix)
            candidate = directory / f'{image_id}{suffix}'
            if candidate.is_file():
                return candidate.resolve()

        raise FileNotFoundError(f'{field} for image_id={image_id} was not found in {directory}')

    @staticmethod
    def _read_visible(path):
        return np.array(Image.open(path).convert('RGB'), copy=True)

    @staticmethod
    def _read_infrared(path):
        return np.array(Image.open(path).convert('L'), copy=True)

    @staticmethod
    def _to_tensor(image):
        array = np.ascontiguousarray(image)
        if array.ndim == 2:
            array = array[..., None]
        return torch.from_numpy(array.transpose(2, 0, 1)).float().div_(255.0)

    def _aligned_crop(self, images):
        heights = {image.shape[0] for image in images}
        widths = {image.shape[1] for image in images}
        if len(heights) != 1 or len(widths) != 1:
            shapes = [image.shape[:2] for image in images]
            raise ValueError(f'Paired image sizes are inconsistent: {shapes}')

        if self.patch_size is None:
            return images

        height = next(iter(heights))
        width = next(iter(widths))
        if height < self.patch_size or width < self.patch_size:
            raise ValueError(
                f'Image size {(height, width)} is smaller than patch_size={self.patch_size}'
            )
        top = random.randint(0, height - self.patch_size)
        left = random.randint(0, width - self.patch_size)
        return [
            image[top:top + self.patch_size, left:left + self.patch_size]
            for image in images
        ]

    def __getitem__(self, index):
        sample = self.samples[index]
        degraded_visible = self._read_visible(sample['degraded_visible_image'])
        degraded_infrared = self._read_infrared(sample['degraded_infrared_image'])
        clean_visible = self._read_visible(sample['clean_visible_image'])
        clean_infrared = self._read_infrared(sample['clean_infrared_image'])

        images = self._aligned_crop(
            [degraded_visible, degraded_infrared, clean_visible, clean_infrared]
        )
        if self.augment:
            images = random_augmentation(*images)

        degraded_visible, degraded_infrared, clean_visible, clean_infrared = [
            self._to_tensor(image) for image in images
        ]

        return {
            'image_id': sample['image_id'],
            'degraded_visible': degraded_visible,
            'degraded_infrared': degraded_infrared,
            'clean_visible': clean_visible,
            'clean_infrared': clean_infrared,
            'visible_degradation': sample['visible_degradation'],
            'infrared_degradation': sample['infrared_degradation'],
            'constraint': sample['constraint'],
        }

    def __len__(self):
        return len(self.samples)


class TrainDataset(DroneVehicleDataset):
    def __init__(self, args):
        super().__init__(
            data_root=args.data_root,
            split='train',
            patch_size=args.patch_size,
            augment=True,
            protocol_path=args.train_protocol or None,
        )


class TestDataset(DroneVehicleDataset):
    def __init__(self, data_root, split='test', protocol_path=None):
        super().__init__(
            data_root=data_root,
            split=split,
            patch_size=None,
            augment=False,
            protocol_path=protocol_path,
        )
