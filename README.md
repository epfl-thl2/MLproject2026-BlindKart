# BLIND KART
----------

This project is to developpe an autonomous copilote and an end-to-end autonomous driver to give access to gaming to blind people. We choose the video game Mario Kart 64. 
The main idea is to connect a camera pointing to a screen and use voice order to guide the blind person in the circuit. 
It trains neural networks (`PilotNet`, `MobileNetV3-Small`, `MobileNetV3+GRU`) to predict continuous steering commands (`left, right, straight`) from raw gameplay frames of *Mario Kart 64* (Mupen64Plus), and supports offline evaluation, screen-capture copilot assistance, autonomous virtual controller driving, and real-world camera inference (`IRL` mode via webcam or phone).

---

## Project Structure

```text
MLproject2026-BlindKart/
├── common.py           # Shared models, loss, normalization, splits, and evaluation metrics
├── prepare.py          # Compiles raw sample folders into X.npy, y.npy, and track_ids.npy
├── prepare_test.py     # Compiles labeled IRL test images into X_test.npy and y_test.npy
├── train_model.py      # Trains a single steering model with early stopping and data augmentation
├── grid_search.py      # Hyperparameter grid search with automatic resume and CSV summary
├── run_model.py        # Runs a trained model on test data, screen copilot, or live camera (IRL)
├── play.py             # Autonomous driving loop sending virtual controller inputs to Mupen64Plus
├── test_generator.py   # Interactive OpenCV frame extractor and labeler for smartphone videos
├── TensorKart/         # Data recording scripts (record.py) and screen/controller utilities
├── data/               # Compiled training and test datasets (.npy)
└── models/             # Saved model checkpoints (model.pt) and training histories


Dependencies
------------------
to install/update the requirements (might take some time)
```bash
pip install -r requirements.txt
```

Dataset
------------------
To download: https://drive.google.com/drive/folders/1W_UUJlnnwffTVOvNsLskIMMJ3nXLslWj?usp=drive_link

Training set generation
-----------------------
We create our training set from gameplay footage and input registration with the script record.py found on the git of TensorKart.
1) launch the emulator : 
    .\mupen64plus-ui-console.exe --input mupen64plus-input-sdl.dll <ROM_NAME>
2) launch the recorder: python 
    .\TensorKart\record.py
3) record the gameplay 

VERY IMPORTANT: we don't provide the ROM due to legal reason

Then with all the subfolders, use prepare.py:
merge all training set in X.npy and y.npy

Default: all subfolders in ./samples, steering only (--y-mask 1 0 0 0 0), resized to 128x128
    python prepare.py --size 128x128

Or specify custom sample folders
    python prepare.py samples/luigi_raceway samples/mario_raceway --size 128x128

Test set generation
--------------------
To create the test set, we use footage taken from a smartphone. test_generator.py take several frame regulary and ask the user to labellize. The labelized images are in test_set_images folder and the scripts creates test_set_labels.csv. 
To run the labelizer for test set: 
    python .\test_generator.py
[A]: left, [W]: straight ahead, [D]: right, [space]: skip, [Q]: leave & register

Compile the test set into data/X_test.npy and data/y_test.npy:
    python prepare_test.py


Training
---------
1. training_model.py : 
Train a model on the compiled dataset (pilotnet, mobilenet_v3_small, or mobilenet_gru) with validation early stopping and optional Sim-to-Real data augmentation:
f.ex. :
Train PilotNet with default hyperparameters
    python train_model.py --arch pilotnet --batch-size 64 --dropout 0.1 --lr 1e-3

Train with Sim-to-Real data augmentation (gaussian, glare, distortion, color, motion, car, border)
    python train_model.py --arch pilotnet --da 1 1 1 1 1 0 0

Train spatio-temporal MobileNetV3-Small + GRU
    python train_model.py --arch mobilenet_gru --seq-len 8 --lr 3e-4




2. grid_search.py:
Take similar argument as training_model.py. 
Start a Grid search on batch size and drop-out if no argument.


Test
---------

1. run_model.py
Inference, AI predicts which direction to take. 

First launch Mupen64Plus and start a race, then run one of the following modes:

Offline Test Set Evaluation (--mode test):
Evaluates the trained model on data/X_test.npy, prints accuracy, balanced accuracy, macro-F1, and confusion matrix, and saves results to metrics_<run>.json:

    python run_model.py --mode test --model models/<run_name>/model.pt

Screen Copilot Mode (--mode copilot):
Captures the emulator window fixed in the top-left corner of the screen (accounting for the Windows title bar and border) and prints live steering directions (left, straight, right) to the terminal:

    python run_model.py --mode copilot --model models/<run_name>/model.pt

Real-World Camera Mode (--mode irl):

Find the Right Camera Index (for IRL Mode)
If you don't have a camera, use app such as Camo Studio
Too find the right index of camera: 
    python -c "import cv2; [print(f'Index {i}:', (r:=cv2.VideoCapture(i).read())[0], r[1].shape if r[0] else None) for i in range(3)]"


Reads the live video feed from the camera pointed at the screen (--cam 0 or 1) and prints predicted steering directions (left, straight, right) to the terminal:
 
    python run_model.py --mode irl --model models/<run_name>/model.pt --cam 1

1. play.py
Antonomous driving AI
Position the Mupen64Plus window in the top-left corner of the screen and let the trained model drive directly via virtual controller inputs:

     play.py --model models/<run_name>/model.pt

Maybe, because of some incompabilities of the gamepad, you need to first save at the start of a race, stop the Mupen64Plus, launch play.py, relaunch Mupen64Plus, load your save and press Enter in the terminal. 


