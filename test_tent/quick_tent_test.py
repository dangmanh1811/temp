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
import os
from tqdm import tqdm


def quick_tent_test():
    """Quick test of Tent adaptation with visualization"""

    # Configuration
    model_path = "/home/s12gb-3/manh/run/PPL/logs_train/Domain3/20250507_190048.313115/checkpoint_100.pth.tar"
    data_dir = "/home/s12gb-3/manh/run/Datasets/Fundus"
    target_domain = "Domain1"
    save_dir = "/home/s12gb-3/manh/run/tent/quick_test_results"
    os.makedirs(save_dir, exist_ok=True)

    print("=== Quick Tent Test ===")
    print(f"Model: {model_path}")
    print(f"Target Domain: {target_domain}")
    print(f"Save Directory: {save_dir}")

    # Load model
    print("\n1. Loading model...")
    model = netd.DeepLab(
        num_classes=2,
        backbone="mobilenet",
        output_stride=16,
        sync_bn=False,
        freeze_bn=False,
    )
    checkpoint = torch.load(model_path, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])

    # Configure for Tent
    print("2. Configuring model for Tent...")
    model = tent.configure_model(model)
    params, param_names = tent.collect_params(model)
    print(f"   Tent will update {len(params)} BatchNorm parameters")

    # Setup Tent
    optimizer = torch.optim.Adam(params, lr=1e-3)
    tented_model = tent.Tent(model, optimizer).cuda()

    # Load data
    print("3. Loading test data...")
    transform_test = transforms.Compose(
        [trans.Resize(512), trans.Normalize_tf(), trans.ToTensor()]
    )

    dataset_test = fundus_dataloader.FundusSegmentation(
        base_dir=data_dir,
        dataset=target_domain,
        split="test/ROIs",
        transform=transform_test,
    )
    test_loader = DataLoader(dataset_test, batch_size=2, shuffle=False, num_workers=2)

    # Test without Tent (baseline)
    print("4. Testing baseline model (without Tent)...")
    model.eval()
    baseline_results = []

    with torch.no_grad():
        for i, sample in enumerate(tqdm(test_loader, desc="Baseline")):
            if i >= 5:  # Only test first 5 batches
                break
            data = sample["image"].cuda()
            target_map = sample["label"]
            img_names = sample["img_name"]

            outputs = model(data)
            pred = torch.sigmoid(outputs).squeeze().cpu().numpy()
            pred_mask = (pred > 0.75).astype(np.uint8)

            # Save baseline visualization
            for j, img_name in enumerate(img_names):
                save_baseline_visualization(
                    data[j],
                    pred_mask[:, j] if pred_mask.ndim > 2 else pred_mask,
                    target_map[j].cpu().numpy(),
                    img_name,
                    save_dir,
                    "baseline",
                )

    # Test with Tent
    print("5. Testing with Tent adaptation...")
    tent_results = []

    for i, sample in enumerate(tqdm(test_loader, desc="Tent")):
        if i >= 5:  # Only test first 5 batches
            break
        data = sample["image"].cuda()
        target_map = sample["label"]
        img_names = sample["img_name"]

        # Forward with Tent adaptation
        outputs = tented_model(data)
        pred = torch.sigmoid(outputs).squeeze().cpu().numpy()
        pred_mask = (pred > 0.75).astype(np.uint8)

        # Save Tent visualization
        for j, img_name in enumerate(img_names):
            save_baseline_visualization(
                data[j],
                pred_mask[:, j] if pred_mask.ndim > 2 else pred_mask,
                target_map[j].cpu().numpy(),
                img_name,
                save_dir,
                "tent",
            )

    print(f"\n6. Results saved to: {save_dir}")
    print("   - baseline_*.png: Results without Tent")
    print("   - tent_*.png: Results with Tent adaptation")
    print("\n=== Test completed! ===")


def save_baseline_visualization(image, pred_mask, gt_mask, img_name, save_path, prefix):
    """Save simple visualization comparing prediction and ground truth"""

    # Convert image tensor to numpy
    if isinstance(image, torch.Tensor):
        image = image.squeeze().cpu().numpy()
        if image.max() <= 1.0:
            image = (image * 255).astype(np.uint8)
        image = np.transpose(image, (1, 2, 0))

    h, w = pred_mask.shape[1:]

    # Create prediction visualization
    pred_vis = np.zeros((h, w, 3), dtype=np.uint8)
    disc = pred_mask[1] == 1
    cup = np.logical_and(pred_mask[0] == 1, disc)
    pred_vis[disc] = [255, 255, 255]  # White for disc
    pred_vis[cup] = [150, 150, 150]  # Gray for cup

    # Create ground truth visualization
    gt_vis = np.zeros((h, w, 3), dtype=np.uint8)
    gt_disc = gt_mask[1]
    gt_cup = np.logical_and(gt_mask[0], gt_disc)
    gt_vis[gt_disc] = [255, 255, 255]  # White for disc
    gt_vis[gt_cup] = [150, 150, 150]  # Gray for cup

    # Create combined visualization
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Original image
    axes[0].imshow(image)
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    # Prediction
    axes[1].imshow(pred_vis)
    axes[1].set_title(f"{prefix.capitalize()} Prediction")
    axes[1].axis("off")

    # Ground Truth
    axes[2].imshow(gt_vis)
    axes[2].set_title("Ground Truth")
    axes[2].axis("off")

    plt.tight_layout()
    plt.savefig(
        os.path.join(save_path, f"{prefix}_{img_name}_comparison.png"),
        dpi=150,
        bbox_inches="tight",
    )
    plt.close()


if __name__ == "__main__":
    quick_tent_test()
