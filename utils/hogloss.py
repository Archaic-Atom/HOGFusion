import torch
import torch.nn.functional as F
import numpy as np

class HOGLayer(torch.nn.Module):
    def __init__(self, nbins=9, cell_size=8, signed_gradient=False, eps=1e-8):
        super().__init__()
        self.nbins = nbins
        self.cell_size = cell_size
        self.signed_gradient = signed_gradient
        self.eps = eps
        angle_span = 2 * np.pi if signed_gradient else np.pi
        angles = torch.tensor([i * angle_span / nbins for i in range(nbins)])
        self.bin_width = angle_span / nbins
        self.register_buffer('angles', angles.view(1, -1, 1, 1))
        self.register_buffer(
            'dx_filter',
            torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3))
        self.register_buffer(
            'dy_filter',
            torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3))

    @staticmethod
    def _to_gray(x):
        if x.shape[1] == 3:
            return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
        return x

    def forward(self, x):
        x_gray = self._to_gray(x)
        dx = F.conv2d(x_gray, self.dx_filter, padding=1)
        dy = F.conv2d(x_gray, self.dy_filter, padding=1)
        magnitude = torch.sqrt(dx.square() + dy.square() + self.eps)
        orientation = torch.atan2(dy, dx + self.eps)
        if not self.signed_gradient:
            orientation = torch.abs(orientation)
            angle_span = np.pi
        else:
            angle_span = 2 * np.pi

        delta = torch.abs(orientation - self.angles)
        delta = torch.minimum(delta, angle_span - delta)
        weights = torch.relu(1.0 - delta / self.bin_width)

        h, w = x_gray.shape[-2:]
        new_h = (h // self.cell_size) * self.cell_size
        new_w = (w // self.cell_size) * self.cell_size
        magnitude = magnitude[:, :, :new_h, :new_w]
        weights = weights[:, :, :new_h, :new_w]
        hist = F.avg_pool2d(weights * magnitude, kernel_size=self.cell_size, stride=self.cell_size)
        hist = hist / (hist.sum(dim=1, keepdim=True) + self.eps)
        return hist


class HOGLoss(torch.nn.Module):
    def __init__(self, loss_type='l1'):
        super().__init__()
        self.hog_layer = HOGLayer()
        self.loss_type = loss_type

    def forward(self, pred, target):
        pred_hog = self.hog_layer(pred)
        target_hog = self.hog_layer(target)
        if self.loss_type.lower() == 'l2':
            return F.mse_loss(pred_hog, target_hog)
        return F.l1_loss(pred_hog, target_hog)