import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

from utils.dataset_utils import TestDataset
from utils.loss_utils import RGB2YCrCb, YCbCr2RGB
from utils.model_utils import build_hogfusion_model


_EPS = 1e-12


def _load_model_checkpoint(model, checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    state_dict = checkpoint.get('state_dict', checkpoint)

    if any(key.startswith('net.') for key in state_dict):
        state_dict = {
            key[4:] if key.startswith('net.') else key: value
            for key, value in state_dict.items()
        }

    incompatible = model.load_state_dict(state_dict, strict=False)
    if incompatible.missing_keys:
        print(f'Missing checkpoint keys: {incompatible.missing_keys}')
    if incompatible.unexpected_keys:
        print(f'Unexpected checkpoint keys: {incompatible.unexpected_keys}')
    return model


def _save_tensor_image(tensor, save_path):
    array = tensor.detach().clamp(0, 1).cpu().numpy()
    if array.shape[0] == 1:
        image = (array[0] * 255.0).round().astype(np.uint8)
    elif array.shape[0] == 3:
        image = (array.transpose(1, 2, 0) * 255.0).round().astype(np.uint8)
    else:
        raise ValueError(f'Only 1-channel or 3-channel images can be saved, got {array.shape}')
    Image.fromarray(image).save(save_path)


def _prepare_saved_fusion(fused, visible):
    if fused.shape[1] == 3:
        return fused
    if fused.shape[1] != 1:
        raise ValueError(f'Fusion output must have 1 or 3 channels, got {fused.shape}')

    _, cbcr = RGB2YCrCb(visible)
    return YCbCr2RGB(fused, cbcr[:, 0:1], cbcr[:, 1:2])


def _tensor_to_hwc255(tensor, bgr=False):
    array = tensor.detach().clamp(0, 1).cpu().numpy()
    if array.ndim != 3:
        raise ValueError(f'Expected a CHW tensor, got shape {array.shape}')
    array = array.transpose(1, 2, 0) * 255.0
    if bgr and array.shape[2] == 3:
        array = array[:, :, ::-1]
    return np.ascontiguousarray(array, dtype=np.float64)


def _to_gray(img):
    img = np.asarray(img, dtype=np.float64)
    if img.size == 0:
        return img
    if np.nanmax(img) <= 1.0:
        img = img * 255.0
    img = np.nan_to_num(img, nan=0.0, posinf=255.0, neginf=0.0)
    img = np.clip(img, 0.0, 255.0)
    if img.ndim == 3 and img.shape[2] == 1:
        return img[:, :, 0]
    if img.ndim == 3 and img.shape[2] >= 3:
        return cv2.cvtColor(
            img[:, :, :3].astype(np.float32), cv2.COLOR_BGR2GRAY
        ).astype(np.float64)
    return np.squeeze(img).astype(np.float64)


def _normalize_to_uint8(img):
    img = np.asarray(img, dtype=np.float64)
    min_v = float(np.min(img))
    max_v = float(np.max(img))
    if max_v == 0.0 and min_v == 0.0:
        return np.zeros_like(img, dtype=np.uint8)
    if max_v - min_v < _EPS:
        return np.zeros_like(img, dtype=np.uint8)
    out = np.round((img - min_v) / (max_v - min_v) * 255.0)
    return np.clip(out, 0, 255).astype(np.uint8)


def _hist_prob(img_u8):
    hist = np.bincount(
        img_u8.reshape(-1).astype(np.int64), minlength=256
    ).astype(np.float64)
    return hist / (hist.sum() + _EPS)


def _entropy_from_prob(probability):
    probability = probability[probability > 0]
    return float(-np.sum(probability * np.log2(probability)))


def _mutual_information_u8(first_u8, second_u8):
    first = first_u8.reshape(-1).astype(np.int64)
    second = second_u8.reshape(-1).astype(np.int64)
    joint = np.bincount(
        first * 256 + second, minlength=256 * 256
    ).reshape(256, 256).astype(np.float64)
    joint = joint / (joint.sum() + _EPS)
    first_probability = joint.sum(axis=1)
    second_probability = joint.sum(axis=0)
    first_entropy = _entropy_from_prob(first_probability)
    second_entropy = _entropy_from_prob(second_probability)
    joint_entropy = _entropy_from_prob(joint.reshape(-1))
    mutual_information = first_entropy + second_entropy - joint_entropy
    return float(max(mutual_information, 0.0))


def _corrcoef(first, second):
    first = np.asarray(first, dtype=np.float64).reshape(-1)
    second = np.asarray(second, dtype=np.float64).reshape(-1)
    first = first - np.mean(first)
    second = second - np.mean(second)
    denominator = np.sqrt(np.sum(first * first) * np.sum(second * second))
    if denominator < _EPS:
        return 0.0
    value = np.sum(first * second) / denominator
    return float(np.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0))


def calculate_sd(fused, ir=None, vis=None):
    return float(np.std(_to_gray(fused), ddof=0))


def calculate_en(fused, ir=None, vis=None):
    fused_gray = _to_gray(fused)
    return _entropy_from_prob(_hist_prob(_normalize_to_uint8(fused_gray)))


def calculate_mi(fused, ir, vis):
    fused_u8 = _normalize_to_uint8(_to_gray(fused))
    ir_u8 = _normalize_to_uint8(_to_gray(ir))
    vis_u8 = _normalize_to_uint8(_to_gray(vis))
    return float(
        _mutual_information_u8(ir_u8, fused_u8)
        + _mutual_information_u8(vis_u8, fused_u8)
    )


def calculate_cc(fused, ir, vis):
    fused_gray = _to_gray(fused)
    ir_gray = _to_gray(ir)
    vis_gray = _to_gray(vis)
    return float(
        0.5 * (
            _corrcoef(fused_gray, ir_gray)
            + _corrcoef(fused_gray, vis_gray)
        )
    )


def calculate_scd(fused, ir, vis):
    fused_gray = _to_gray(fused)
    ir_gray = _to_gray(ir)
    vis_gray = _to_gray(vis)
    return float(
        _corrcoef(fused_gray - vis_gray, ir_gray)
        + _corrcoef(fused_gray - ir_gray, vis_gray)
    )


def _filter2_same(img, kernel):
    return cv2.filter2D(
        img.astype(np.float64),
        -1,
        np.asarray(kernel, dtype=np.float64),
        borderType=cv2.BORDER_REFLECT,
    )


def _gaussian_kernel(size=11, sigma=1.5):
    axis = np.arange(size, dtype=np.float64) - (size - 1) / 2.0
    xx, yy = np.meshgrid(axis, axis)
    kernel = np.exp(-(xx * xx + yy * yy) / (2.0 * sigma * sigma))
    kernel /= kernel.sum() + _EPS
    return kernel


def _vifp_single(reference, distorted, sigma_nsq=2.0):
    reference = np.asarray(reference, dtype=np.float64)
    distorted = np.asarray(distorted, dtype=np.float64)
    numerator = 0.0
    denominator = 0.0

    for scale in range(1, 5):
        size = 2 ** (4 - scale + 1) + 1
        sigma = size / 5.0
        kernel = _gaussian_kernel(size, sigma)
        if scale > 1:
            reference = _filter2_same(reference, kernel)[::2, ::2]
            distorted = _filter2_same(distorted, kernel)[::2, ::2]

        reference_mean = _filter2_same(reference, kernel)
        distorted_mean = _filter2_same(distorted, kernel)
        reference_variance = (
            _filter2_same(reference * reference, kernel)
            - reference_mean * reference_mean
        )
        distorted_variance = (
            _filter2_same(distorted * distorted, kernel)
            - distorted_mean * distorted_mean
        )
        covariance = (
            _filter2_same(reference * distorted, kernel)
            - reference_mean * distorted_mean
        )
        reference_variance = np.maximum(reference_variance, 0.0)
        distorted_variance = np.maximum(distorted_variance, 0.0)

        gain = covariance / (reference_variance + _EPS)
        residual_variance = distorted_variance - gain * covariance

        mask = reference_variance < _EPS
        gain[mask] = 0.0
        residual_variance[mask] = distorted_variance[mask]
        reference_variance[mask] = 0.0

        mask = distorted_variance < _EPS
        gain[mask] = 0.0
        residual_variance[mask] = 0.0

        mask = gain < 0
        residual_variance[mask] = distorted_variance[mask]
        gain[mask] = 0.0
        residual_variance = np.maximum(residual_variance, _EPS)

        numerator += float(np.sum(np.log2(
            1.0
            + (gain * gain) * reference_variance
            / (residual_variance + sigma_nsq)
        )))
        denominator += float(np.sum(np.log2(
            1.0 + reference_variance / sigma_nsq
        )))

    if denominator < _EPS:
        return 0.0
    return float(max(numerator / denominator, 0.0))


def calculate_vif(fused, ir, vis):
    fused_gray = _to_gray(fused)
    ir_gray = _to_gray(ir)
    vis_gray = _to_gray(vis)
    return float(
        _vifp_single(ir_gray, fused_gray)
        + _vifp_single(vis_gray, fused_gray)
    )


def calculate_psnr(img1, img2):
    img1 = np.asarray(img1, dtype=np.float64)
    img2 = np.asarray(img2, dtype=np.float64)
    if img1.shape != img2.shape:
        raise ValueError(f'Image shapes differ: {img1.shape} and {img2.shape}')
    mse = np.mean((img1 - img2) ** 2)
    if mse == 0:
        return float('inf')
    return float(20.0 * np.log10(255.0 / np.sqrt(mse)))


def _ssim_single_channel(img1, img2):
    constant1 = (0.01 * 255.0) ** 2
    constant2 = (0.03 * 255.0) ** 2
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())

    mean1 = cv2.filter2D(img1, -1, window)[5:-5, 5:-5]
    mean2 = cv2.filter2D(img2, -1, window)[5:-5, 5:-5]
    mean1_square = mean1 ** 2
    mean2_square = mean2 ** 2
    mean_product = mean1 * mean2
    variance1 = cv2.filter2D(img1 ** 2, -1, window)[5:-5, 5:-5] - mean1_square
    variance2 = cv2.filter2D(img2 ** 2, -1, window)[5:-5, 5:-5] - mean2_square
    covariance = cv2.filter2D(img1 * img2, -1, window)[5:-5, 5:-5] - mean_product

    ssim_map = (
        (2.0 * mean_product + constant1)
        * (2.0 * covariance + constant2)
        / (
            (mean1_square + mean2_square + constant1)
            * (variance1 + variance2 + constant2)
        )
    )
    return float(ssim_map.mean())


def calculate_ssim(img1, img2):
    img1 = np.asarray(img1, dtype=np.float64)
    img2 = np.asarray(img2, dtype=np.float64)
    if img1.shape != img2.shape:
        raise ValueError(f'Image shapes differ: {img1.shape} and {img2.shape}')
    if img1.ndim == 2:
        return _ssim_single_channel(img1, img2)
    if img1.ndim == 3:
        return float(np.mean([
            _ssim_single_channel(img1[:, :, channel], img2[:, :, channel])
            for channel in range(img1.shape[2])
        ]))
    raise ValueError(f'Unsupported image shape for SSIM: {img1.shape}')


def _evaluate_image_metrics(
    fused,
    restored_visible,
    restored_infrared,
    degraded_visible,
    degraded_infrared,
    clean_visible,
    clean_infrared,
):
    fused_image = _tensor_to_hwc255(fused)
    restored_visible_image = _tensor_to_hwc255(restored_visible)
    restored_infrared_image = _tensor_to_hwc255(restored_infrared)
    degraded_visible_image = _tensor_to_hwc255(degraded_visible)
    degraded_infrared_image = _tensor_to_hwc255(degraded_infrared)
    clean_visible_image = _tensor_to_hwc255(clean_visible)
    clean_infrared_image = _tensor_to_hwc255(clean_infrared)

    # No-reference fusion metrics compare the fused image with the two source
    # images supplied to the network. Convert RGB to BGR for _to_gray.
    degraded_visible_bgr = np.ascontiguousarray(
        degraded_visible_image[:, :, ::-1]
    )

    return {
        'SD': calculate_sd(fused_image),
        'EN': calculate_en(fused_image),
        'MI': calculate_mi(
            fused_image, restored_infrared_image, restored_visible_image
        ),
        'CC': calculate_cc(
            fused_image, restored_infrared_image, restored_visible_image
        ),
        'SCD': calculate_scd(
            fused_image, restored_infrared_image, restored_visible_image
        ),
        'VIF': calculate_vif(
            fused_image, restored_infrared_image, restored_visible_image
        ),
        'VIS_PSNR': calculate_psnr(restored_visible_image, clean_visible_image),
        'VIS_SSIM': calculate_ssim(restored_visible_image, clean_visible_image),
        'IR_PSNR': calculate_psnr(restored_infrared_image, clean_infrared_image),
        'IR_SSIM': calculate_ssim(restored_infrared_image, clean_infrared_image),
    }


def _print_average_metrics(metric_sums, sample_count):
    averages = {
        name: value / sample_count
        for name, value in metric_sums.items()
    }
    print(f'\nAverage metrics over {sample_count} images:')
    print(
        'Fusion  | '
        f"SD: {averages['SD']:.4f}  "
        f"EN: {averages['EN']:.4f}  "
        f"MI: {averages['MI']:.4f}  "
        f"CC: {averages['CC']:.4f}  "
        f"SCD: {averages['SCD']:.4f}  "
        f"VIF: {averages['VIF']:.4f}"
    )
    print(
        'Restored VIS | '
        f"PSNR: {averages['VIS_PSNR']:.4f} dB  "
        f"SSIM: {averages['VIS_SSIM']:.4f}"
    )
    print(
        'Restored IR  | '
        f"PSNR: {averages['IR_PSNR']:.4f} dB  "
        f"SSIM: {averages['IR_SSIM']:.4f}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', type=str, default='/data1/zhuzhidong/Datasets/FinalUAV/rootdata/DroneVehicle')
    parser.add_argument('--split', type=str, default='test', choices=['train','val', 'test'])
    parser.add_argument('--protocol', type=str, default='',
                        help='Optional protocol JSON. Empty uses the split default.')
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--output_path', type=str, default='output')
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--cuda', type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)

    device = torch.device(
        f'cuda:{args.cuda}' if torch.cuda.is_available() else 'cpu'
    )
    dataset = TestDataset(
        data_root=args.data_root,
        split=args.split,
        protocol_path=args.protocol or None,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        pin_memory=torch.cuda.is_available(),
        shuffle=False,
        drop_last=False,
        num_workers=args.num_workers,
    )

    model = build_hogfusion_model()
    model = _load_model_checkpoint(model, args.checkpoint)
    model.to(device).eval()

    output_path = Path(args.output_path)
    fusion_output_path = output_path / 'fusion'
    restored_visible_output_path = output_path / 'restored_vis'
    restored_infrared_output_path = output_path / 'restored_ir'
    fusion_output_path.mkdir(parents=True, exist_ok=True)
    restored_visible_output_path.mkdir(parents=True, exist_ok=True)
    restored_infrared_output_path.mkdir(parents=True, exist_ok=True)

    metric_sums = {
        'SD': 0.0,
        'EN': 0.0,
        'MI': 0.0,
        'CC': 0.0,
        'SCD': 0.0,
        'VIF': 0.0,
        'VIS_PSNR': 0.0,
        'VIS_SSIM': 0.0,
        'IR_PSNR': 0.0,
        'IR_SSIM': 0.0,
    }
    sample_count = 0

    with torch.no_grad():
        for batch in tqdm(dataloader):
            visible = batch['degraded_visible'].to(device, non_blocking=True)
            infrared = batch['degraded_infrared'].to(device, non_blocking=True)
            clean_visible = batch['clean_visible'].to(device, non_blocking=True)
            clean_infrared = batch['clean_infrared'].to(device, non_blocking=True)

            fused, restored_visible, restored_infrared = model(
                visible,
                infrared,
                return_restoration=True,
            )
            fused = fused.clamp(0, 1)
            restored_visible = restored_visible.clamp(0, 1)
            restored_infrared = restored_infrared.clamp(0, 1)
            fused_to_save = _prepare_saved_fusion(fused, visible).clamp(0, 1)

            for index, image_id in enumerate(batch['image_id']):
                _save_tensor_image(
                    fused_to_save[index],
                    fusion_output_path / f'{image_id}.png',
                )
                _save_tensor_image(
                    restored_visible[index],
                    restored_visible_output_path / f'{image_id}.png',
                )
                _save_tensor_image(
                    restored_infrared[index],
                    restored_infrared_output_path / f'{image_id}.png',
                )

                image_metrics = _evaluate_image_metrics(
                    fused[index],
                    restored_visible[index],
                    restored_infrared[index],
                    visible[index],
                    infrared[index],
                    clean_visible[index],
                    clean_infrared[index],
                )
                for name, value in image_metrics.items():
                    metric_sums[name] += value
                sample_count += 1

    if sample_count == 0:
        raise RuntimeError('No test samples were evaluated.')
    _print_average_metrics(metric_sums, sample_count)


if __name__ == '__main__':
    main()
