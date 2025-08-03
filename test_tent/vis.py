import torch
import os
import os.path as osp
import numpy as np
import cv2
import argparse
from tqdm import tqdm
from torch.utils.data import DataLoader
from torchvision import transforms
from dataloaders import fundus_dataloader
from dataloaders import custom_transforms as trans
import networks.deeplabv3 as netd


def get_args():
	parser = argparse.ArgumentParser(description="Pseudo label visualization with GT overlay")
	parser.add_argument('--model-path', type=str, default='./logs/Domain4/20250623_093856.918357/checkpoint_160.pth.tar')
	parser.add_argument('--dataset', type=str, default='Domain1', help='Dataset domain name')
	parser.add_argument('--gpu', type=str, default='0', help='GPU id')
	parser.add_argument('--batch-size', type=int, default=1, help='Batch size for testing')
	parser.add_argument('--pseudo-threshold', type=float, default=0.75, help='Threshold for pseudo label mask')
	parser.add_argument('--out-stride',type=int,default=16)
	parser.add_argument('--sync-bn',type=bool,default=True)
	parser.add_argument('--freeze-bn',type=bool,default=False)
	parser.add_argument('--data-dir', default='../Datasets/Fundus/')
	return parser.parse_args()


def get_boundary(mask, thickness=2):
	contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
	boundary = np.zeros_like(mask, dtype=np.uint8)
	cv2.drawContours(boundary, contours, -1, 1, thickness)
	return boundary


def render_with_gt_overlay(pred_mask, gt_mask):
	h, w = pred_mask.shape[1:]
	vis = np.zeros((h, w, 3), dtype=np.uint8)

	# Pseudo labels
	disc = pred_mask[1] == 1
	cup = np.logical_and(pred_mask[0] == 1, disc)
	vis[disc] = [255, 255, 255]
	vis[cup] = [150, 150, 150]

	# Ground truth boundaries
	gt_disc = gt_mask[1]
	gt_cup = np.logical_and(gt_mask[0], gt_disc)
	disc_border = get_boundary(gt_disc, thickness=2)
	cup_border = get_boundary(gt_cup, thickness=2)

	vis[cup_border == 1] = [255, 0, 0]
	vis[disc_border == 1] = [0, 255, 0]

	return vis


def replace_ext(img_name):
	return os.path.splitext(img_name)[0] + '.png'


def main():
	args = get_args()
	args.save_dir = f'./{args.dataset}_vis'
	os.makedirs(args.save_dir, exist_ok=True)

	# --- Transforms ---
	transform_test = transforms.Compose([
		trans.Resize(512),
		trans.Normalize_tf(),
		trans.ToTensor()
	])

	# --- Dataset ---
	dataset_test = fundus_dataloader.FundusSegmentation(
		base_dir=args.data_dir, dataset=args.dataset, split='test/ROIs', transform=transform_test)
	test_loader = DataLoader(dataset_test, batch_size=args.batch_size, shuffle=False, num_workers=2)

	# --- Model ---
	model = netd.DeepLab(num_classes=2, backbone='mobilenet', output_stride=16, sync_bn=False, freeze_bn=False)
	model.load_state_dict(torch.load(f'./logs/{args.dataset}/best_model.pth'), strict=False)

	model.eval()
	model.cuda()
	# model = netd.DeepLab(num_classes=2, backbone='mobilenet', output_stride=args.out_stride, sync_bn=args.sync_bn, freeze_bn=args.freeze_bn).cuda()
	# checkpoint = torch.load(args.model_path)
	# model.load_state_dict(checkpoint['model_state_dict'])
	# model.eval()

	# --- Inference ---
	with torch.no_grad():
		for sample in tqdm(test_loader):
			image_tensor = sample['image'].cuda()
			img_name = sample['img_name'][0]
			gt_mask = sample['label'][0].cpu().numpy()

			# pred_logits, _ = model(image_tensor)
			pred_logits = model(image_tensor)
			pred = torch.sigmoid(pred_logits).squeeze().cpu().numpy()
			pred_mask = (pred > args.pseudo_threshold).astype(np.uint8)

			vis_overlay = render_with_gt_overlay(pred_mask, gt_mask)
			save_path = osp.join(args.save_dir, replace_ext(img_name))
			cv2.imwrite(save_path, vis_overlay[:, :, ::-1])
			print(f"Saved: {save_path}")

if __name__ == "__main__":
	main()
