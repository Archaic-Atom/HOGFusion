import argparse


parser = argparse.ArgumentParser()

parser.add_argument('--epochs', type=int, default=100,
                    help='Maximum number of training epochs.')
parser.add_argument('--batch_size', type=int, default=4,
                    help='Batch size per process/GPU.')
parser.add_argument('--lr', type=float, default=1e-4,
                    help='Learning rate.')
parser.add_argument('--patch_size', type=int, default=128,
                    help='Aligned training crop size.')
parser.add_argument('--num_workers', type=int, default=16,
                    help='Number of data-loading workers.')

parser.add_argument('--data_root', type=str, default='/data1/zhuzhidong/Datasets/FinalUAV/rootdata/DroneVehicle',
                    help='Root directory of the DroneVehicle dataset.')
parser.add_argument('--train_protocol', type=str, default='',
                    help='Optional train protocol JSON. Empty uses degraded/train/train_protocol.json.')

parser.add_argument('--lambda_vis_l1', type=float, default=0.2,
                    help='Weight of the restored-visible L1 loss.')
parser.add_argument('--lambda_ir_l1', type=float, default=0.2,
                    help='Weight of the restored-infrared L1 loss.')

parser.add_argument('--output_path', type=str, default='output/',
                    help='Output directory.')
parser.add_argument('--ckpt_path', type=str, default='ckpt/',
                    help='Checkpoint directory.')
parser.add_argument('--wblogger', type=str, default='HOGFusion',
                    help='Weights & Biases project name. Use an empty string to use TensorBoard.')
parser.add_argument('--use_ckpt', action='store_true',
                    help='Resume training from --ckpt_dir.')
parser.add_argument('--ckpt_dir', type=str, default='',
                    help='Checkpoint used when --use_ckpt is enabled.')
parser.add_argument('--num_gpus', type=int, default=4,
                    help='Number of GPUs used by Lightning.')

options = parser.parse_args()
