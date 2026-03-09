import os
import cv2
import matplotlib.pyplot as plt

# Count images in each split
for split in ['train', 'valid', 'test']:
    path = f'data/{split}/images'
    images = [f for f in os.listdir(path) 
              if f.endswith('.jpg') or f.endswith('.png')]
    print(f'{split}: {len(images)} images')

# Show 6 sample images from training set
image_folder = 'data/train/images'
images = [f for f in os.listdir(image_folder) 
          if f.endswith('.jpg') or f.endswith('.png')]

fig, axes = plt.subplots(2, 3, figsize=(12, 8))
fig.suptitle('ZN Slide Dataset Preview', fontsize=16)

for i, ax in enumerate(axes.flat):
    if i < len(images):
        img = cv2.imread(os.path.join(image_folder, images[i]))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        ax.imshow(img)
        ax.set_title(f'Sample {i+1}')
        ax.axis('off')

plt.tight_layout()

os.makedirs('results', exist_ok=True)
plt.savefig('results/dataset_preview.png')
print('Preview saved to results/dataset_preview.png')
plt.show()