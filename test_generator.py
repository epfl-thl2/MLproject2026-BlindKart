#python script to labellized test set from videos easily
import cv2
import csv
import os

#command tutorial: at each image, choose a label: 
# [A]: left, [W]: straight ahead, [D]: right, [space]: skip, [Q]: leave

# --- CONFIGURATION ---
VIDEO_PATH = "video_iphone.mp4"   # name of the video
OUTPUT_DIR = "test_set_images"    # files to register test samples
CSV_PATH = "test_set_labels.csv"  # path to csv file (where we register the labels)
FRAME_SKIP = 15                   # nbr of frame per screnshot (f.ex. 1 screenshot in 15frames)
IMG_SIZE = (128, 128)             # expect resolution,  must be chosen according to CNN

os.makedirs(OUTPUT_DIR, exist_ok=True)
cap = cv2.VideoCapture(VIDEO_PATH)

frame_count = 0
saved_count = 0

print("Commandes : [A] Gauche (-1) | [W] Tout droit (0) | [D] Droite (1) | [Espace] Ignorer | [Q] Quitter")

with open(CSV_PATH, mode='w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(["image_name", "steer"]) # En-tête du CSV

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        if frame_count % FRAME_SKIP != 0:
            continue

        # show image for labeling
        cv2.imshow("Annotation Test Set (A/W/D ou Espace)", frame)
        key = cv2.waitKey(0) & 0xFF 

        steer = None
        if key == ord('a'):
            steer = -1.0  # left
        elif key == ord('w'):
            steer = 0.0   # straight
        elif key == ord('d'):
            steer = 1.0   # right
        elif key == ord(' '):
            continue      # ignore 
        elif key == ord('q'):
            break         # register + leave 

        
        if steer is not None:
            img_name = f"test_{saved_count:04d}.jpg"
            img_path = os.path.join(OUTPUT_DIR, img_name)

            # redimension
            resized_frame = cv2.resize(frame, IMG_SIZE)
            cv2.imwrite(img_path, resized_frame)

            # write in the CSV
            writer.writerow([img_name, steer])
            saved_count += 1
            print(f"Sauvegardé : {img_name} -> Steer: {steer}")

cap.release()
cv2.destroyAllWindows()
print(f"Terminé ! {saved_count} images prêtes pour le test.")