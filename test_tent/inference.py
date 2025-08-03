import torch
import networks.deeplabv3 as netd
import tent
from PIL import Image
from dataloaders import custom_transforms as trans
from torchvision import transforms
import numpy as np
import matplotlib.pyplot as plt
import os

model = netd.DeepLab(num_classes=2, backbone='mobilenet', output_stride=16, sync_bn=False, freeze_bn=False)
model.load_state_dict(torch.load('/home/s12gb-3/manh/run/tent/logs/Domain1/best_model.pth'), strict=False)

model.eval()

model.cuda()

transform = transforms.Compose([
	trans.Resize(512),
	trans.Normalize_tf(),
	trans.ToTensor()
])

save_dir = '/home/s12gb-3/manh/run/tent/results/Domain1'
if not os.path.exists(save_dir):
	os.makedirs(save_dir, exist_ok=True)

for img_name in os.listdir('/home/s12gb-3/manh/run/Datasets/Fundus/Domain1/test/ROIs/image'):
	with torch.no_grad():
		image = Image.open(f'/home/s12gb-3/manh/run/Datasets/Fundus/Domain1/test/ROIs/image/{img_name}').convert('RGB')
		label = Image.open(f'/home/s12gb-3/manh/run/Datasets/Fundus/Domain1/test/ROIs/mask/{img_name}').convert('L')
		sample = transform({'image': image, 'label': label, 'img_name': 'img.png'})
		input_tensor = sample['image'].unsqueeze(0).cuda()
		pred_logits = model(input_tensor)
		pred = torch.sigmoid(pred_logits).squeeze().cpu().numpy()
		pred_mask = (pred > 0.75).astype(np.uint8)
		pred_mask = pred_mask.transpose(1, 2, 0)
		# Khởi tạo ảnh scalar
		scalar_mask = np.zeros((pred_mask.shape[0], pred_mask.shape[1]), dtype=np.uint8)

		# Gán giá trị theo điều kiện
		scalar_mask[np.all(pred_mask == [0, 0], axis=-1)] = 255  # background
		scalar_mask[np.all(pred_mask == [0, 1], axis=-1)] = 128  # disc
		scalar_mask[np.all(pred_mask == [1, 1], axis=-1)] = 0    # cup

	plt.imsave(f'/home/s12gb-3/manh/run/tent/results/Domain1/{img_name}', scalar_mask, cmap='gray')



