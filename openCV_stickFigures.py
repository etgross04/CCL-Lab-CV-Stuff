# Import dependencies
import cv2
# Read Images + shrink them
img = cv2.imread('SVO_MP4/left000780.png')
new_width = int(img.shape[1] * 0.5)
new_height = int(img.shape[0] * 0.5)
print(new_width, new_height)
resized_img = cv2.resize(img, (new_width, new_height), interpolation=cv2.INTER_AREA)
# Display Image
#cv2.imshow('Original Image',resized_img)
#cv2.waitKey(0)
# Print error message if image is null
if img is None:
    print('Could not read image')
# Draw line on image
imageLine = resized_img.copy()
pointA = (200,80)
pointB = (450,80)
cv2.line(imageLine, pointA, pointB, (255, 255, 0), thickness=3, lineType=cv2.LINE_AA)
cv2.imshow('Image Line', imageLine)
cv2.waitKey(0)