# Object-Detection_Cement_Industry
Cement Project

# YOLOv8 Shape Measurement System

A real-time object detection and measurement system developed using YOLOv8, OpenCV, and Python. 
This project captures live video from a webcam, detects objects using a custom YOLOv8 segmentation model, 
and calculates the dimensions of detected objects such as length, width, and area automatically.

--------------------------------------------------

PROJECT OVERVIEW

The system uses computer vision and deep learning techniques to identify objects from a live webcam feed. 
Detected objects inside the selected Region of Interest (ROI) are measured using contour analysis and 
pixel-to-real-world conversion.

The application also displays measurements in real time and stores the results in text files for future reference.

--------------------------------------------------

FEATURES

- Real-time object detection using YOLOv8
- Object segmentation and contour extraction
- Automatic length, width, and area measurement
- Region of Interest (ROI) based detection
- Pixel-to-mm calibration using reference length
- Live webcam visualization
- Scrollable measurement side panel
- Automatic result logging with timestamps
- Optimized detection interval for better performance

--------------------------------------------------

TECHNOLOGIES USED

- Python
- OpenCV
- NumPy
- YOLOv8 (Ultralytics)

--------------------------------------------------

PROJECT STRUCTURE

project/
|
|-- main.py              # Main application source code
|-- best.pt              # Trained YOLOv8 model
|-- results/             # Saved result files
|-- README.txt

--------------------------------------------------

INSTALLATION

Install the required libraries using pip:

pip install ultralytics opencv-python numpy

--------------------------------------------------

RUN THE PROJECT

Execute the following command:

python main.py

--------------------------------------------------

HOW THE SYSTEM WORKS

1. The webcam captures live video frames.
2. YOLOv8 detects and segments objects from the frame.
3. Objects inside the ROI are selected for processing.
4. Contours are extracted from segmentation masks.
5. The system calculates:
   - Length
   - Width
   - Area
6. Measurements are converted from pixels to centimeters using calibration.
7. Results are displayed on screen and stored in a text file.

--------------------------------------------------

ROI CONFIGURATION

The Region of Interest (ROI) limits the detection area to improve accuracy.

Example:

ROI_X, ROI_Y = 100, 80
ROI_W, ROI_H = 400, 300

--------------------------------------------------

CALIBRATION

The system uses a known reference length for converting pixels into real-world measurements.

Example:

REFERENCE_LENGTH_MM = 100.0

--------------------------------------------------

CONTROLS

Q    -> Quit Application
ESC  -> Exit Window

--------------------------------------------------

OUTPUT

Example measurement output:

rectangle.1 | L:12.45 cm W:5.32 cm A:66.21 cm2
circle.1    | L:8.21 cm  W:8.10 cm A:52.84 cm2

All results are automatically saved inside the results/ folder.

--------------------------------------------------

APPLICATIONS

- Industrial object measurement
- Quality inspection systems
- Shape analysis
- Smart manufacturing
- Automated dimension checking
- Computer vision research projects


--------------------------------------------------

AUTHOR

Developed using YOLOv8 and OpenCV for real-time object detection and measurement applications.
