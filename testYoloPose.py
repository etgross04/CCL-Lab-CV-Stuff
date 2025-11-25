from ultralytics import YOLO

model = YOLO("yolo11m-pose.pt")

source = ['SVO_MP4/left000780.png', 'SVO_MP4/left000801.png', 'SVO_MP4/left000802.png', 'SVO_MP4/left000803.png']

results = model.predict(source, imgsz=1080)

for result in results:
    boxes = result.boxes  # Boxes object for bounding box outputs
    masks = result.masks  # Masks object for segmentation masks outputs
    keypoints = result.keypoints  # Keypoints object for pose outputs
    probs = result.probs  # Probs object for classification outputs
    obb = result.obb  # Oriented boxes object for OBB outputs
    result.show()  # display to screen
    #print(keypoints)
    result.save(filename="result.jpg")  # save to disk

#Print out how far away head is from camera
#Given keypoints from SVO frame, get depth map for this frame and position and annotate image, make lines between keypoints
#Figure out how to get my gpu working, output one single mp4 file, loop through mp4 file and do as before