import torch

from net.hogfusion_arch import HOGFusionNet


def build_hogfusion_model():
    return HOGFusionNet(
            dim=36,
            num_blocks=(2, 2, 3, 4),
            num_refinement_blocks=2,
            heads=(1, 2, 4, 8)
        )

def unpack_training_outputs(outputs):
    """Return (fused, restored_visible, restored_infrared)."""
    if not isinstance(outputs, (tuple, list)) or len(outputs) != 3:
        raise TypeError(
            'HOGFusionNet must return (fused, restored_visible, restored_infrared) '
            'during training.'
        )

    fused, restored_visible, restored_infrared = outputs
    if not all(torch.is_tensor(item) for item in outputs):
        raise TypeError('All HOGFusionNet training outputs must be tensors.')
    return fused, restored_visible, restored_infrared


def extract_fused_output(outputs):
    """Return the fused tensor produced by HOGFusionNet in evaluation mode."""
    if not torch.is_tensor(outputs):
        raise TypeError(
            'HOGFusionNet must return only the fused tensor during evaluation.'
        )
    return outputs
