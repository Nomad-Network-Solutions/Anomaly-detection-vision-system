from ultralytics import YOLO
from glob import glob
import os 
import cv2
from tqdm import tqdm

good_images = "testing/good"
ng_images = "testing_cam0_1_nuts/ng"
missing_images = "testing/missing"
false_images = "testing/false"
ng_with_extra = "testing/ng_with_extra"
os.makedirs(good_images,exist_ok=True)
os.makedirs(ng_images,exist_ok=True)
os.makedirs(missing_images,exist_ok=True)
os.makedirs(false_images,exist_ok=True)
os.makedirs(ng_with_extra,exist_ok=True)

images = glob("/home/keval/Downloads/testing/ng/*.*",recursive=True)
model = YOLO("/home/keval/Downloads/v2_n8_1280_29092025_v8_all/weights/an02-seg-1280-20250925.onnx",task="segment")

for image_path in tqdm(images):
    print(image_path)
    image = cv2.imread(image_path)
    # results = YOLO("/home/keval/Downloads/best.pt").predict(source=image,conf=0.3,save=True,save_txt=True)
    results = model.predict(source=image,conf=0.2,imgsz=1280)[0]
    annotated_frame = results.plot()
    print(image.shape)
    print(annotated_frame.shape)
    merged = cv2.hconcat([image, annotated_frame])
    cv2.namedWindow('Result', cv2.WINDOW_NORMAL)
    cv2.imshow('Result', merged)
    
    #user press 'g' for good, 'n' for ng, 'm' for missing, 'f' for false, 'e' for ng with extra
    key = cv2.waitKey(0)
    if key == ord('g'):
        cv2.imwrite(os.path.join(good_images, os.path.basename(image_path)), merged)
    elif key == ord('n'):
        cv2.imwrite(os.path.join(ng_images, os.path.basename(image_path)), merged)
    elif key == ord('m'):
        cv2.imwrite(os.path.join(missing_images, os.path.basename(image_path)), merged)
    elif key == ord('f'):
        cv2.imwrite(os.path.join(false_images, os.path.basename(image_path)), merged)
    elif key == ord('e'):
        cv2.imwrite(os.path.join(ng_with_extra, os.path.basename(image_path)), merged)
    elif key == 27:  # ESC key to exit
        break
    
    
    

