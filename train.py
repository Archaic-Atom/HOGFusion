import os

import lightning.pytorch as pl
import torch.nn as nn
import torch.optim as optim
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger
from torch.utils.data import DataLoader

from options import options as opt
from utils.dataset_utils import TrainDataset
from utils.loss_utils import Fusionloss, rgb2gray
from utils.hogloss import HOGLoss
from utils.model_utils import build_hogfusion_model, unpack_training_outputs
from utils.schedulers import LinearWarmupCosineAnnealingLR

os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:25'


class HOGFusionModule(pl.LightningModule):
    def __init__(self, lr=1e-4, lambda_vis_l1=1.0, lambda_ir_l1=1.0):
        super().__init__()
        self.save_hyperparameters()
        self.net = build_hogfusion_model()
        self.l1_loss = nn.L1Loss()
        # Preserve the repository's original fusion-image loss definition.
        self.fusion_loss = Fusionloss(1, 2)
        self.hog_loss = HOGLoss(loss_type='l1')

    def forward(self, visible, infrared):
        return self.net(visible, infrared)

    def training_step(self, batch, batch_idx):
        degraded_visible = batch['degraded_visible']
        degraded_infrared = batch['degraded_infrared']
        clean_visible = batch['clean_visible']
        clean_infrared = batch['clean_infrared']

        outputs = self.net(degraded_visible, degraded_infrared)
        fused, restored_visible, restored_infrared = unpack_training_outputs(outputs)

        clean_visible_gray = rgb2gray(clean_visible)
        loss_fusion, loss_in, loss_grad, loss_laplacian = self.fusion_loss(
            fused, clean_visible_gray, clean_infrared
        )
        loss_vis_l1 = self.l1_loss(restored_visible, clean_visible) + self.hog_loss(restored_visible, clean_visible)
        loss_ir_l1 = self.l1_loss(restored_infrared, clean_infrared) + self.hog_loss(restored_infrared, clean_infrared)

        loss = (
            loss_fusion
            + self.hparams.lambda_vis_l1 * loss_vis_l1
            + self.hparams.lambda_ir_l1 * loss_ir_l1
        )

        batch_size = degraded_visible.shape[0]
        self.log('train_loss', loss, prog_bar=True, on_step=True, on_epoch=True,
                 batch_size=batch_size, sync_dist=True)
        self.log('loss_fusion', loss_fusion, on_step=True, on_epoch=True,
                 batch_size=batch_size, sync_dist=True)
        self.log('loss_vis_l1', loss_vis_l1, on_step=True, on_epoch=True,
                 batch_size=batch_size, sync_dist=True)
        self.log('loss_ir_l1', loss_ir_l1, on_step=True, on_epoch=True,
                 batch_size=batch_size, sync_dist=True)
        self.log('loss_fusion_intensity', loss_in, on_epoch=True,
                 batch_size=batch_size, sync_dist=True)
        self.log('loss_fusion_gradient', loss_grad, on_epoch=True,
                 batch_size=batch_size, sync_dist=True)
        self.log('loss_fusion_laplacian', loss_laplacian, on_epoch=True,
                 batch_size=batch_size, sync_dist=True)
        return loss

    def lr_scheduler_step(self, scheduler, metric):
        scheduler.step(self.current_epoch)

    def configure_optimizers(self):
        optimizer = optim.AdamW(
            filter(lambda parameter: parameter.requires_grad, self.parameters()),
            lr=self.hparams.lr,
        )
        scheduler = LinearWarmupCosineAnnealingLR(
            optimizer=optimizer,
            warmup_epochs=5,
            max_epochs=180,
        )
        return [optimizer], [scheduler]


def main():
    print('Options')
    print(opt)

    logger = TensorBoardLogger(save_dir='logs/')

    trainset = TrainDataset(opt)
    trainloader = DataLoader(
        trainset,
        batch_size=opt.batch_size,
        pin_memory=True,
        shuffle=True,
        drop_last=True,
        num_workers=opt.num_workers,
    )

    model = HOGFusionModule(
        lr=opt.lr,
        lambda_vis_l1=opt.lambda_vis_l1,
        lambda_ir_l1=opt.lambda_ir_l1,
    )
    checkpoint_callback = ModelCheckpoint(
        dirpath=opt.ckpt_path,
        every_n_epochs=1,
        save_top_k=-1,
        save_last=True
    )

    strategy = 'ddp_find_unused_parameters_true' if opt.num_gpus > 1 else 'auto'
    trainer = pl.Trainer(
        max_epochs=opt.epochs,
        accelerator='auto',
        devices=opt.num_gpus,
        strategy=strategy,
        logger=logger,
        callbacks=[checkpoint_callback],
    )

    ckpt_path = opt.ckpt_dir if opt.use_ckpt else None
    trainer.fit(model=model, train_dataloaders=trainloader, ckpt_path=ckpt_path)


if __name__ == '__main__':
    main()
