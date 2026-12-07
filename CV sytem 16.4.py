"""""""""""""""""""""""""""""""""""""""""""""""""""""
Author: Owen Wilson
Module: 7001 Group Project
Title: Brachyotherapy Robot Computer Vision System Version : 16.4

Description: It detects the center of a cross from a live camera feed and produces a grid overlay.

Method:
captures a live camera feed, 
converts it to greyscale, 
applies adaptive thresholding, 
detects edges, 
identifies horizontal and vertical lines using Hough Transform,
estimates its centre location, 
calculates a pixel-to-millimetre conversion, 
overlays a 60 mm x 60 mm grid at 5 mm spacing.

Version: V16
"""""""""""""""""""""""""""""""""""""""""""""""

import cv2  # OpenCV image processing library
import numpy as np  # Numerical operations library


# Camera Setup

camera_index = 0  # Select USB webcam

cap = cv2.VideoCapture(camera_index)  # Open camera stream

if not cap.isOpened():  # Check camera opened correctly

    print("Failed to open camera")  # Display error message

    exit()  # Stop program

print("Camera opened successfully")  # Confirm connection

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)  # Request frame width

cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)  # Request frame height

# Main Loop

while True:  # Continuously process frames

    ret, frame = cap.read()  # Capture current frame

    if not ret:  # Verify frame captured correctly

        print("Failed to capture frame")  # Display error message

        break  # Exit processing loop

    image = frame.copy()  # Create working image

    output = image.copy()  # Create output image for overlays

    height, width = image.shape[:2]  # Extract image dimensions

    # Greyscale Conversion

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )  # Convert colour image into greyscale

    # Adaptive Threshold

    mask = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31,
        8
    )  # Convert image into binary mask

    # Morphology

    kernel = np.ones(
        (3, 3),
        np.uint8
    )  # Create morphology kernel

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel
    )  # Remove small isolated noise

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel
    )  # Fill small gaps in detected cross

    # Square ROI

    roi_size = int(
        min(width, height) * 0.5
    )  # Create square ROI equal to 50% of image size

    roi_x1 = (width - roi_size) // 2  # Left ROI boundary

    roi_y1 = (height - roi_size) // 2  # Upper ROI boundary

    roi_x2 = roi_x1 + roi_size  # Right ROI boundary

    roi_y2 = roi_y1 + roi_size  # Lower ROI boundary

    roi_mask = mask[
        roi_y1:roi_y2,
        roi_x1:roi_x2
    ]  # Crop mask to ROI

    # Dilate Cross

    roi_mask = cv2.dilate(
        roi_mask,
        np.ones((5, 5), np.uint8),
        iterations=1
    )  # Thicken cross lines for improved Hough detection

    # Edge Detection

    edges = cv2.Canny(
        roi_mask,
        50,
        150
    )  # Detect edges inside ROI

    # Hough Transform

    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=15,
        minLineLength=30,
        maxLineGap=80
    )  # Detect line segments

    horizontal_lines = []  # Store horizontal line candidates

    vertical_lines = []  # Store vertical line candidates

    # Classify Lines

    if lines is not None:

        for line in lines:

            line = np.array(line).flatten()  # Convert line structure into 1D array

            if len(line) != 4:  # Verify valid line detected

                continue

            x1, y1, x2, y2 = line  # Extract line coordinates

            angle = np.degrees(
                np.arctan2(
                    y2 - y1,
                    x2 - x1
                )
            )  # Calculate line angle

            length = np.sqrt(
                (x2 - x1) ** 2 +
                (y2 - y1) ** 2
            )  # Calculate line length

            line_cx = (x1 + x2) / 2  # Calculate line centre x

            line_cy = (y1 + y2) / 2  # Calculate line centre y

            distance = np.sqrt(
                (line_cx - roi_size / 2) ** 2 +
                (line_cy - roi_size / 2) ** 2
            )  # Distance from ROI centre

            if abs(angle) < 20:  # Accept near-horizontal lines

                horizontal_lines.append({
                    "coords": (x1, y1, x2, y2),
                    "length": length,
                    "distance": distance
                })

            elif abs(angle) > 70:  # Accept near-vertical lines

                vertical_lines.append({
                    "coords": (x1, y1, x2, y2),
                    "length": length,
                    "distance": distance
                })

    # Sort Lines By Distance

    horizontal_lines = sorted(
        horizontal_lines,
        key=lambda l: l["distance"]
    )  # Sort horizontals closest to ROI centre first

    vertical_lines = sorted(
        vertical_lines,
        key=lambda l: l["distance"]
    )  # Sort verticals closest to ROI centre first

    horizontal_lines = horizontal_lines[:10]  # Keep strongest horizontal candidates

    vertical_lines = vertical_lines[:10]  # Keep strongest vertical candidates
        # Process Detection

    if len(horizontal_lines) > 0 and len(vertical_lines) > 0:  # Continue only if both line types exist

        horizontal_y = np.mean([  # Average horizontal line positions

            (
                line["coords"][1] +
                line["coords"][3]
            ) / 2

            for line in horizontal_lines

        ])

        vertical_x = np.mean([  # Average vertical line positions

            (
                line["coords"][0] +
                line["coords"][2]
            ) / 2

            for line in vertical_lines

        ])

        centre_x = int(
            roi_x1 + vertical_x
        )  # Convert ROI x-coordinate back into image coordinates

        centre_y = int(
            roi_y1 + horizontal_y
        )  # Convert ROI y-coordinate back into image coordinates

        longest_horizontal = max(
            horizontal_lines,
            key=lambda l: l["length"]
        )  # Find longest horizontal line

        longest_vertical = max(
            vertical_lines,
            key=lambda l: l["length"]
        )  # Find longest vertical line

        horizontal_length = longest_horizontal["length"]  # Store horizontal line length

        vertical_length = longest_vertical["length"]  # Store vertical line length

        pixels_per_mm_x = horizontal_length / 60  # Calculate horizontal pixel-to-mm scale

        pixels_per_mm_y = vertical_length / 60  # Calculate vertical pixel-to-mm scale

        # Draw ROI

        cv2.rectangle(
            output,
            (roi_x1, roi_y1),
            (roi_x2, roi_y2),
            (0,255,255),
            2
        )  # Draw square ROI boundary

        # Draw Accepted Horizontal Lines

        for line in horizontal_lines:

            x1, y1, x2, y2 = line["coords"]  # Extract horizontal line coordinates

            cv2.line(
                output,
                (x1 + roi_x1, y1 + roi_y1),
                (x2 + roi_x1, y2 + roi_y1),
                (255,0,0),
                1
            )  # Draw horizontal line detection

        # Draw Accepted Vertical Lines

        for line in vertical_lines:

            x1, y1, x2, y2 = line["coords"]  # Extract vertical line coordinates

            cv2.line(
                output,
                (x1 + roi_x1, y1 + roi_y1),
                (x2 + roi_x1, y2 + roi_y1),
                (0,255,255),
                1
            )  # Draw vertical line detection

        # Draw Centre

        cv2.drawMarker(
            output,
            (centre_x, centre_y),
            (0,0,255),
            markerType=cv2.MARKER_CROSS,
            markerSize=30,
            thickness=3
        )  # Draw detected cross centre

        # Generate Grid

        for x_mm in range(-30, 31, 5):  # Generate x grid positions

            for y_mm in range(-30, 31, 5):  # Generate y grid positions

                px = int(
                    centre_x +
                    x_mm * pixels_per_mm_x
                )  # Convert x mm coordinate into pixel location

                py = int(
                    centre_y +
                    y_mm * pixels_per_mm_y
                )  # Convert y mm coordinate into pixel location

                cv2.circle(
                    output,
                    (px, py),
                    2,
                    (0,255,0),
                    -1
                )  # Draw individual grid point

        # Grid Boundary

        half_x = int(
            30 * pixels_per_mm_x
        )  # Calculate half grid width

        half_y = int(
            30 * pixels_per_mm_y
        )  # Calculate half grid height

        cv2.rectangle(
            output,
            (
                centre_x - half_x,
                centre_y - half_y
            ),
            (
                centre_x + half_x,
                centre_y + half_y
            ),
            (0,255,0),
            2
        )  # Draw outer grid boundary

        # Display Information

        info = [

            f"Centre X: {centre_x}",
            f"Centre Y: {centre_y}",

            f"H Length: {horizontal_length:.1f}px",
            f"V Length: {vertical_length:.1f}px",

            f"Scale X: {pixels_per_mm_x:.2f}px/mm",
            f"Scale Y: {pixels_per_mm_y:.2f}px/mm"

        ]  # Store information text

        y_pos = 30  # Starting y-position for text

        for text in info:

            cv2.putText(
                output,
                text,
                (20, y_pos),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0,0,255),
                2
            )  # Display information on screen

            y_pos += 25  # Move down for next line

    # Display Windows

    cv2.imshow(
        "Live Cross Detection V16",
        output
    )  # Show processed output image

    cv2.imshow(
        "Threshold Mask",
        roi_mask
    )  # Show thresholded ROI

    cv2.imshow(
        "Edges",
        edges
    )  # Show Canny edge detection result

    if cv2.waitKey(1) & 0xFF == ord('q'):  # Press Q to exit

        break

# Cleanup

cap.release()  # Release camera resource

cv2.destroyAllWindows()  # Close all OpenCV windows