import torch
import tent
import networks.deeplabv3 as netd
from dataloaders import fundus_dataloader
from dataloaders import custom_transforms as trans
from torchvision import transforms
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
import cv2
import argparse
import os
from tqdm import tqdm
from utils.metrics import *


def get_args():
	parser = argparse.ArgumentParser()
	parser.add_argument(
		"--model-path",
		type=str,
		default="../PPL/logs_train/Domain3/20250507_190048.313115/checkpoint_100.pth.tar",
	)
	parser.add_argument(
     	"--data-dir", 
      	type=str, 
       	default="../Datasets/Fundus"
    )
	parser.add_argument(
		"--dataset",
		type=str,
		default="Domain1",
		help="Target domain for adaptation",
	)
	parser.add_argument("--batch-size", type=int, default=8)
	parser.add_argument("--lr", type=float, default=5e-4)
	parser.add_argument("--num-epochs", type=int, default=10)
	parser.add_argument("--log-dir", type=str, default="./logs")
	parser.add_argument(
		"--pseudo-threshold",
		type=float,
		default=0.75,
		help="Threshold for pseudo label mask",
	)
 
	return parser.parse_args()


def get_boundary(mask, thickness=2):
	contours, _ = cv2.findContours(
		mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
	)
	boundary = np.zeros_like(mask, dtype=np.uint8)
	cv2.drawContours(boundary, contours, -1, 1, thickness)
	return boundary

def visualize_pred(pred_mask, save_path):
	"""
		This function aim to visualize the prediction mask of an image.
	"""
	if isinstance(pred_mask, torch.Tensor):
		pred_mask = pred_mask.cpu().numpy()
		
	pred_mask = pred_mask.astype(np.uint8)
	
	h, w = pred_mask.shape[1:]
	pred_vis = np.zeros((h, w, 3), dtype=np.uint8)
	disc = pred_mask[1] == 1
	cup = np.logical_and(pred_mask[0] == 1, disc)
	pred_vis[disc] = [255, 255, 255]  # White for disc
	pred_vis[cup] = [150, 150, 150]  # Gray for cup
 
	cv2.imwrite(save_path, pred_vis[:, :, ::-1])
	
def create_visualization(image, pred_mask, gt_mask, img_name, save_path):
	# Denormalize image
	if isinstance(image, torch.Tensor):
		image = image.squeeze().cpu().numpy()
		image = (image + 1) * 127.5
		image = image.astype(np.uint8)
		image = image.transpose(1, 2, 0)

	# Ensure masks are numpy arrays with correct data types
	if isinstance(pred_mask, torch.Tensor):
		pred_mask = pred_mask.cpu().numpy()

	if isinstance(gt_mask, torch.Tensor):
		gt_mask = gt_mask.cpu().numpy()

	# Convert to uint8 for proper boolean indexing
	pred_mask = pred_mask.astype(np.uint8)
	gt_mask = gt_mask.astype(np.uint8)

	h, w = pred_mask.shape[1:]

	# Create prediction visualization
	pred_vis = np.zeros((h, w, 3), dtype=np.uint8)
	disc = pred_mask[1] == 1
	cup = np.logical_and(pred_mask[0] == 1, disc)
	pred_vis[disc] = [255, 255, 255]  # White for disc
	pred_vis[cup] = [150, 150, 150]  # Gray for cup

	# Create ground truth visualization
	gt_vis = np.zeros((h, w, 3), dtype=np.uint8)
	gt_disc = gt_mask[1] == 1
	gt_cup = np.logical_and(gt_mask[0] == 1, gt_disc)
	gt_vis[gt_disc] = [255, 255, 255]  # White for disc
	gt_vis[gt_cup] = [150, 150, 150]  # Gray for cup

	# Create overlay visualization
	overlay_vis = pred_vis.copy()
	disc_border = get_boundary(gt_disc, thickness=2)
	cup_border = get_boundary(gt_cup, thickness=2)
	overlay_vis[cup_border == 1] = [255, 0, 0]  # Red for cup boundary
	overlay_vis[disc_border == 1] = [0, 255, 0]  # Green for disc boundary

	# Create combined visualization
	fig, axes = plt.subplots(2, 2, figsize=(12, 10))

	# Original image
	axes[0, 0].imshow(image)
	axes[0, 0].set_title("Original Image")
	axes[0, 0].axis("off")

	# Prediction
	axes[0, 1].imshow(pred_vis)
	axes[0, 1].set_title("Prediction")
	axes[0, 1].axis("off")

	# Ground Truth
	axes[1, 0].imshow(gt_vis)
	axes[1, 0].set_title("Ground Truth")
	axes[1, 0].axis("off")

	# Overlay
	axes[1, 1].imshow(overlay_vis)
	axes[1, 1].set_title("Prediction + GT Boundaries")
	axes[1, 1].axis("off")

	plt.tight_layout()
	plt.savefig(
		os.path.join(save_path, f"{img_name}_visualization.png"),
		dpi=150,
		bbox_inches="tight",
	)
	plt.close()

	# Save individual components
	cv2.imwrite(os.path.join(save_path, f"{img_name}_pred.png"), pred_vis[:, :, ::-1])
	cv2.imwrite(os.path.join(save_path, f"{img_name}_gt.png"), gt_vis[:, :, ::-1])
	cv2.imwrite(
		os.path.join(save_path, f"{img_name}_overlay.png"), overlay_vis[:, :, ::-1]
	)


def main():
	args = get_args()

	# Create save directories
	log_dir = os.path.join(args.log_dir, args.dataset)
	visualizion_dir = os.path.join(".", f"{args.dataset}_vis")
	os.makedirs(log_dir, exist_ok=True)
	os.makedirs(visualizion_dir, exist_ok=True)

	# Load model
	print(f"Loading model from {args.model_path}")
	model = netd.DeepLab(
		num_classes=2,
		backbone="mobilenet",
		output_stride=16,
		sync_bn=False,
		freeze_bn=False,
	)
	checkpoint = torch.load(args.model_path, weights_only=False)
	model.load_state_dict(checkpoint["model_state_dict"])

	# Configure model for Tent
	model = tent.configure_model(model)
	params, param_names = tent.collect_params(model)

	# Setup optimizer and Tent
	optimizer = torch.optim.Adam(params, lr=args.lr, betas=(0.9, 0.99))
	tented_model = tent.Tent(model, optimizer).cuda()

	# Setup data
	transform_test = transforms.Compose(
		[trans.Resize(512), trans.Normalize_tf(), trans.ToTensor()]
	)

	dataset_test = fundus_dataloader.FundusSegmentation(
		base_dir=args.data_dir,
		dataset=args.dataset,
		split="test/ROIs",
		transform=transform_test,
	)
	test_loader = DataLoader(
		dataset_test, batch_size=args.batch_size, shuffle=False, num_workers=2
	)

	# Setup logging
	log_path = os.path.join(log_dir, "tent_adaptation.log")
	logger = open(log_path, "w")

	best_dice = 0.0

	for epoch in range(1, args.num_epochs + 1):
		logger.write(f"-------------------------------- Epoch {epoch}/{args.num_epochs} --------------------------------\n")

		val_dice_epoch = {"cup": np.array([]), "disc": np.array([])}
		val_assd_epoch = {"cup": np.array([]), "disc": np.array([])}

		for batch_idx, sample in enumerate(tqdm(test_loader, desc=f"Epoch {epoch}/{args.num_epochs}")):
			images = sample["image"].cuda()
			labels = sample["label"]
			img_names = sample["img_name"]

			predictions = tented_model(images)

			dice_cup, dice_disc = dice_coeff_2label(predictions, labels)
			val_dice_epoch["cup"] = np.append(val_dice_epoch["cup"], dice_cup)
			val_dice_epoch["disc"] = np.append(val_dice_epoch["disc"], dice_disc)

			assd = assd_compute(predictions, labels)
			val_assd_epoch["cup"] = np.append(val_assd_epoch["cup"], assd[:, 0])
			val_assd_epoch["disc"] = np.append(val_assd_epoch["disc"], assd[:, 1])

			if epoch == 1: # Only visualize for first epoch
				pred = torch.sigmoid(predictions).squeeze().detach().cpu().numpy()
				pred_masks = (pred > args.pseudo_threshold).astype(np.uint8)

				for idx, img_name in enumerate(img_names):
					pred_mask = pred_masks[idx]
					save_path = os.path.join(visualizion_dir, "Non_Overlay", f"{img_name}")
					os.makedirs(os.path.dirname(save_path), exist_ok=True)
					visualize_pred(pred_mask, save_path)

		# Calculate average metrics
		avg_dice = [np.mean(val_dice_epoch["cup"]), np.mean(val_dice_epoch["disc"])]
		std_dice = [np.std(val_dice_epoch["cup"]), np.std(val_dice_epoch["disc"])]

		val_assd_epoch["cup"] = np.delete(
			val_assd_epoch["cup"], np.where(val_assd_epoch["cup"] == -1)
		)
		val_assd_epoch["disc"] = np.delete(
			val_assd_epoch["disc"], np.where(val_assd_epoch["disc"] == -1)
		)

		avg_assd = [np.mean(val_assd_epoch["cup"]), np.mean(val_assd_epoch["disc"])]
		std_assd = [np.std(val_assd_epoch["cup"]), np.std(val_assd_epoch["disc"])]

		print(
			f"Cup Dice: {avg_dice[0]:.4f}±{std_dice[0]:.4f}, Disc Dice: {avg_dice[1]:.4f}±{std_dice[1]:.4f}"
		)
		print(
			f"Cup ASSD: {avg_assd[0]:.4f}±{std_assd[0]:.4f}, Disc ASSD: {avg_assd[1]:.4f}±{std_assd[1]:.4f}"
		)

		logger.write(
			f"Cup Dice: {avg_dice[0]:.4f}±{std_dice[0]:.4f}, Disc Dice: {avg_dice[1]:.4f}±{std_dice[1]:.4f}\n"
		)
		logger.write(
			f"Cup ASSD: {avg_assd[0]:.4f}±{std_assd[0]:.4f}, Disc ASSD: {avg_assd[1]:.4f}±{std_assd[1]:.4f}\n"
		)

		# Save best model
		current_dice = (avg_dice[0] + avg_dice[1]) / 2
		if current_dice > best_dice:
			best_dice = current_dice
			torch.save(
				tented_model.model.state_dict(),
				os.path.join(log_dir, "best_model.pth"),
			)
			print(f"New best model saved! Average Dice: {best_dice:.4f}")
			logger.write(
				f"New best model at epoch {epoch} with average Dice: {best_dice:.4f}\n"
			)

		logger.flush()

	logger.close()
	
	print(f"\nTent adaptation completed! Best average Dice: {best_dice:.4f}")
	print(f"Logs saved to: {log_dir}")
	print(f"Visualizations saved to: {visualizion_dir}")


if __name__ == "__main__":
	main()
