import torch
import tent
import itertools
import networks.deeplabv3 as netd
from dataloaders import fundus_dataloader
from dataloaders import custom_transforms as trans
from torchvision import transforms
from torch.utils.data import DataLoader
import numpy as np
from utils.metrics import *
import argparse
import os

parser = argparse.ArgumentParser()
parser.add_argument('--model-path', type=str, default="/home/s12gb-3/manh/run/PPL/logs_train/Domain3/20250507_190048.313115/checkpoint_100.pth.tar")
parser.add_argument('--data-dir', type=str, default="/home/s12gb-3/manh/run/Datasets/Fundus")
parser.add_argument('--target-domain', type=str, default="Domain1")
parser.add_argument('--batch-size', type=int, default=8)
parser.add_argument('--lr', type=float, default=5e-4)
parser.add_argument('--num-epochs', type=int, default=20)
parser.add_argument('--save-path', type=str, default='/home/s12gb-3/manh/run/tent/logs')
args = parser.parse_args()
pretrained_model_path = args.model_path

model = netd.DeepLab(num_classes=2, backbone='mobilenet', output_stride=16, sync_bn=False, freeze_bn=False)
checkpoint = torch.load(pretrained_model_path, weights_only=False)
model.load_state_dict(checkpoint['model_state_dict'])

model = tent.configure_model(model)

params, param_names = tent.collect_params(model)

# optimizer = torch.optim.SGD(params, lr=1e-3, momentum=0.9)
optimizer = torch.optim.Adam(params, lr=args.lr, betas=(0.9, 0.99))

tented_model = tent.Tent(model, optimizer).cuda()

data_dir = args.data_dir
composed_transforms_test = transforms.Compose([
    trans.Resize(512),
    trans.Normalize_tf(),
    trans.ToTensor()
])
dataset_test = fundus_dataloader.FundusSegmentation(
    base_dir=data_dir,
    dataset=args.target_domain,
    split='test/ROIs',
    transform=composed_transforms_test
)
test_loader = DataLoader(dataset_test, batch_size=args.batch_size, shuffle=False, num_workers=2)

if not os.path.exists(f'{args.save_path}/{args.target_domain}'):
    os.makedirs(f'{args.save_path}/{args.target_domain}', exist_ok=True)
    
logger = open(f'{args.save_path}/{args.target_domain}/log.txt', 'w')

best_dice = 0.0

for epoch in range(1, args.num_epochs + 1):
    val_dice_epoch = {'cup': np.array([]), 'disc': np.array([])}
    val_assd_epoch = {'cup': np.array([]), 'disc': np.array([])}
    for batch_idx, sample in enumerate(test_loader):
        data = sample['image']
        target_map = sample['label']
        data = data.cuda()
        predictions = tented_model(data)
            
        dice_cup, dice_disc = dice_coeff_2label(predictions, target_map)
        val_dice_epoch['cup'] = np.append(val_dice_epoch['cup'], dice_cup)
        val_dice_epoch['disc'] = np.append(val_dice_epoch['disc'], dice_disc)

        assd = assd_compute(predictions, target_map)
        val_assd_epoch['cup'] = np.append(val_assd_epoch['cup'], assd[:, 0])
        val_assd_epoch['disc'] = np.append(val_assd_epoch['disc'], assd[:, 1])
            
    avg_dice = [0.0, 0.0, 0.0, 0.0]
    std_dice = [0.0, 0.0, 0.0, 0.0]
    avg_assd = [0.0, 0.0, 0.0, 0.0]
    std_assd = [0.0, 0.0, 0.0, 0.0]
    
    avg_dice[0] = np.mean(val_dice_epoch['cup'])
    avg_dice[1] = np.mean(val_dice_epoch['disc'])
    std_dice[0] = np.std(val_dice_epoch['cup'])
    std_dice[1] = np.std(val_dice_epoch['disc'])
    
    val_assd_epoch['cup'] = np.delete(val_assd_epoch['cup'], np.where(val_assd_epoch['cup'] == -1))
    val_assd_epoch['disc'] = np.delete(val_assd_epoch['disc'], np.where(val_assd_epoch['disc'] == -1))
    avg_assd[0] = np.mean(val_assd_epoch['cup'])
    avg_assd[1] = np.mean(val_assd_epoch['disc'])
    std_assd[0] = np.std(val_assd_epoch['cup'])
    std_assd[1] = np.std(val_assd_epoch['disc'])
    
    
    print(f"--------------------------------Epoch {epoch}--------------------------------")
    print(f"Cup dice: {avg_dice[0]:.4f}+-{std_dice[0]:.4f}, Disc dice: {avg_dice[1]:.4f}+-{std_dice[1]:.4f}")
    print(f"Cup assd: {avg_assd[0]:.4f}+-{std_assd[0]:.4f}, Disc assd: {avg_assd[1]:.4f}+-{std_assd[1]:.4f}")
   
    
    logger.write(f"--------------------------------Epoch {epoch}--------------------------------\n")
    logger.write(f"Cup dice: {avg_dice[0]:.4f}+-{std_dice[0]:.4f}, Disc dice: {avg_dice[1]:.4f}+-{std_dice[1]:.4f}\n")
    logger.write(f"Cup assd: {avg_assd[0]:.4f}+-{std_assd[0]:.4f}, Disc assd: {avg_assd[1]:.4f}+-{std_assd[1]:.4f}\n")
    
    if (avg_dice[0] + avg_dice[1]) / 2 > best_dice:
        best_dice = (avg_dice[0] + avg_dice[1]) / 2
        
        # original_model = netd.DeepLab(num_classes=2, backbone='mobilenet', output_stride=16, sync_bn=False, freeze_bn=False)
        # original_model.load_state_dict(tented_model.model.state_dict())
        # original_model.eval()
        torch.save(original_model.state_dict(), f'{args.save_path}/{args.target_domain}/best_model.pth')
        logger.write(f"New best dice: {best_dice:.4f} at epoch {epoch}\n")
        print(f"New best dice: {best_dice:.4f} at epoch {epoch}!")
    logger.flush()
    
    
logger.close()
    