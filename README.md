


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
1) launch the emulator : .\mupen64plus-ui-console.exe --input mupen64plus-input-sdl.dll <ROM_NAME>
2) launch the recorder: python .\TensorKart\record.py
3) record the gameplay 

Test set generation
--------------------
To create the test set, we use footage taken from a smartphone. test_generator.py take several frame regulary and ask the user to labellize. The labelized images are in test_set_images folder and the scripts creates test_set_labels.csv. 
To run the labelizer for test set: python .\test_generator.py
[A]: left, [W]: straight ahead, [D]: right, [space]: skip, [Q]: leave & register



run model
---------
to know which cam to use : python -c "import cv2; [print(f'Index {i}:', (r:=cv2.VideoCapture(i).read())[0], r[1].shape if r[0] else None) for i in range(3)]"


