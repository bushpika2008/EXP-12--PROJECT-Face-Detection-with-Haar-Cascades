# EXP-12--PROJECT-Face-Detection-with-Haar-Cascades
### Developed By 
### Name : BUSHPIKA C
### REG NO : 212225230038
# EXP-12--PROJECT-Face-Detection-with-Haar-Cascades

## Aim

To perform Region of Interest (ROI) Segmentation using Bitwise AND, Handwriting Detection, and Object Detection with Labels using MobileNet-SSD in an image using OpenCV.

## Software Required

- Python
- Jupyter Notebook / Anaconda
- OpenCV
- NumPy
- Matplotlib
- MobileNet-SSD model files

## Algorithm

### I) ROI Segmentation in an Image using Bitwise AND

1. Import the required libraries.
2. Read and display the input image.
3. Select the Region of Interest (ROI) from the image.
4. Create a mask and apply the Bitwise AND operation.
5. Display the segmented image.

### II) Handwriting Detection in an Image

1. Import the required libraries.
2. Read the handwriting image.
3. Convert the image into grayscale and apply Gaussian blur.
4. Detect edges and contours in the image.
5. Draw bounding boxes around the detected handwriting and display the result.

### III) Object Detection with Labels in an Image using MobileNet-SSD

1. Import the required libraries and load the MobileNet-SSD model.
2. Read the input image.
3. Convert the image into a blob using `blobFromImage()`.
4. Detect objects and identify their class labels.
5. Draw bounding boxes with object labels and confidence scores, then display the image.

## Program

### I) ROI Segmentation in an Image using Bitwise AND
```
import cv2
import numpy as np
import matplotlib.pyplot as plt
```
```
# Step 1: Read the image and convert the image into RGB
image = cv2.imread('bush.jpeg')    # Replace with your image path
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
```
```
plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis('on')
plt.show()
```
```
roi = image[480:700, 360:520]
mask = np.zeros_like(image)
mask[480:700, 360:520] = roi
```
```
segmented_roi = cv2.bitwise_and(image, mask)
```
```
segmented_roi_rgb = cv2.cvtColor(segmented_roi, cv2.COLOR_BGR2RGB)
plt.imshow(segmented_roi_rgb)
plt.title("Segmented ROI")
plt.axis('off')
plt.show()
```

### II) Handwriting Detection in an Image
```
import cv2
import numpy as np
import matplotlib.pyplot as plt
```
```
image = cv2.imread('bushhandwriting.jpeg') 
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
```
```
plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis('off')
```
```
gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
```
```
blurred_image = cv2.GaussianBlur(gray_image, (5, 5), 0)
```
```
edges = cv2.Canny(blurred_image, 50, 150)
```
```
plt.imshow(edges, cmap='gray')
plt.title("Canny Edge Detection")
plt.axis('off')
```
```
contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
```
```
result_image = image.copy()  # Create a copy of the original image to draw bounding boxes
for contour in contours:
    if cv2.contourArea(contour) > 50:  # Filter out small areas
        x, y, w, h = cv2.boundingRect(contour)  # Get the bounding box for the contour
        cv2.rectangle(result_image, (x, y), (x + w, y + h), (0, 255, 0), 2)
```
```
plt.imshow(cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB))
plt.title("Handwriting Detection")
plt.axis('off')
```


### III) Object Detection with Labels using MobileNet-SSD

```
import cv2
import matplotlib.pyplot as plt

# Load MobileNet-SSD model
config_file = "deploy.prototxt"
weights = "mobilenet_iter_73000.caffemodel"

net = cv2.dnn.readNetFromCaffe(config_file, weights)

# Load the same image used in your notebook
image = cv2.imread('photo.jpeg') 

if image is None:
    print("Error: Image not found. Check the image path.")
else:
    # Convert image to blob
    blob = cv2.dnn.blobFromImage(
        image,
        scalefactor=0.007843,
        size=(300, 300),
        mean=127.5
    )

    net.setInput(blob)
    detections = net.forward()

    # MobileNet-SSD class labels
    classes = [
        "background", "aeroplane", "bicycle", "bird", "boat",
        "bottle", "bus", "car", "cat", "chair", "cow",
        "diningtable", "dog", "horse", "motorbike", "person",
        "pottedplant", "sheep", "sofa", "train", "tvmonitor"
    ]

    height, width = image.shape[:2]

    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]

        if confidence > 0.5:
            class_id = int(detections[0, 0, i, 1])

            x1 = int(detections[0, 0, i, 3] * width)
            y1 = int(detections[0, 0, i, 4] * height)
            x2 = int(detections[0, 0, i, 5] * width)
            y2 = int(detections[0, 0, i, 6] * height)

            label = classes[class_id]
            text = f"{label}: {confidence * 100:.2f}%"

            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(image, text, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 255, 0), 2)

    # Display detected objects
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    plt.figure(figsize=(10, 7))
    plt.imshow(image_rgb)
    plt.title("Object Detection using MobileNet-SSD")
    plt.axis("off")
    plt.show()
```

## Output

### I) ROI Segmentation :

<img width="416" height="402" alt="image" src="https://github.com/user-attachments/assets/7fb72477-f498-4f76-ad80-ebc30577e3ad" />

<img width="320" height="410" alt="image" src="https://github.com/user-attachments/assets/352de23e-ca94-4137-9c9b-b9c88364f23d" />


### II) Handwriting Detection

<img width="652" height="265" alt="image" src="https://github.com/user-attachments/assets/b623d887-75dd-4385-8898-9744821605d6" />

<img width="782" height="297" alt="image" src="https://github.com/user-attachments/assets/b846144e-fc76-466b-bebf-c74b120f8226" />

<img width="675" height="272" alt="image" src="https://github.com/user-attachments/assets/1b3ab1ef-7484-4909-a69f-6bff21d97e19" />


### III) Object Detection with Labels

<img width="943" height="462" alt="Screenshot 2026-11-30 225035" src="https://github.com/user-attachments/assets/fe0de45b-ca5f-4057-83a0-4631d983dd67" />



## Result

Thus, ROI Segmentation using Bitwise AND, Handwriting Detection, and Object Detection with Labels using MobileNet-SSD were performed successfully using OpenCV.
