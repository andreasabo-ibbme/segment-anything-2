import cv2
import os, glob

from icecream import ic
from generate_image_utils import imread, imwrite  # handle non-ASCII filenames

# Thumb backgrounds (N:\BabakTaati\Andrea_EDS\DLC\backgrounds_thumb) are already 1920x1080,
# so only the fifth-finger photos need trimming.
TRI_PC = True
if TRI_PC:
	NDRIVE_PREFIX = r"/home/saboa/mnt/ndrive_andrea/BabakTaati"
else:
	NDRIVE_PREFIX = "N:\\BabakTaati"
BACKGROUND_IN = os.path.join(NDRIVE_PREFIX, "Andrea_EDS", "DLC", "new_thumb_bg")
BACKGROUND_OUT = os.path.join(NDRIVE_PREFIX, "Andrea_EDS", "DLC", "backgrounds_thumb")

# IMAGES_TO_EDIT = ["IMG_6351.jpg", "IMG_6352.jpg", "IMG_6354.jpg", "IMG_6358.jpg", "IMG_6356.jpg"]
# IMAGES_TO_EDIT = ["IMG_6350.jpg"] #, "IMG_6352.jpg", "IMG_6354.jpg", "IMG_6358.jpg", "IMG_6356.jpg"]

IMAGES_TO_EDIT = None


OUTPUT_SIZE = (1920, 1080)
scale_factor = 1.1
def center_bottom_crop(img, dim):
	"""Returns center cropped image
	Args:
	img: image to be center cropped
	dim: dimensions (width, height) to be cropped
	"""
	width, height = img.shape[1], img.shape[0]

	# process crop width and height for max available dimension
	crop_width = dim[0] if dim[0]<img.shape[1] else img.shape[1]
	crop_height = dim[1] if dim[1]<img.shape[0] else img.shape[0] 
	mid_x, mid_y = int(width/2), int(height/2)
	cw2, ch2 = int(crop_width/2), int(crop_height/2) 
	crop_img = img[height-crop_height:height, mid_x-cw2:mid_x+cw2]
	return crop_img


if __name__ == "__main__":
	os.makedirs(BACKGROUND_OUT, exist_ok=True)
	
	if IMAGES_TO_EDIT is None:
		# Only image files: the folder also holds a Windows Thumbs.db cache
		full_image_names = [
			f for f in glob.glob(os.path.join(BACKGROUND_IN, "*"))
			if os.path.splitext(f)[1].lower() in (".jpg", ".jpeg", ".png")
		]
		IMAGES_TO_EDIT = [os.path.basename(f) for f in full_image_names]

 
	for image_name in IMAGES_TO_EDIT:
		full_file = os.path.join(BACKGROUND_IN, image_name)
		image = imread(full_file)
		
		# Resize by the scale factor, then crop the middle
		image = cv2.resize(image, (int(OUTPUT_SIZE[0]*scale_factor), int(OUTPUT_SIZE[1] *scale_factor)))
		
		ccrop_img = center_bottom_crop(image, OUTPUT_SIZE)
		output_name = os.path.join(BACKGROUND_OUT, image_name)
		imwrite(output_name, ccrop_img)

	pass