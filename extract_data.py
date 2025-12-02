import cv2
import easyocr
import pandas as pd
import numpy as np
import sys
import os
from collections import defaultdict

# --- Step 1: Preprocess Image ---
def preprocess_image(image_path):
    image = cv2.imread(image_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    thresh = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 11, 2
    )
    return thresh, image

# --- Step 2: Extract Text with EasyOCR ---
def extract_text(image_path):
    reader = easyocr.Reader(["en"], gpu=False)
    results = reader.readtext(image_path)
    text_data = {item[1]: item[0] for item in results}  # {text: bbox}
    return text_data

# --- Step 3: Detect Data Points with OpenCV ---
def detect_data_points(thresh_image):
    contours, _ = cv2.findContours(thresh_image, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    data_points = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if 5 < area < 100:  # Adjust based on your plot
            x, y, w, h = cv2.boundingRect(cnt)
            data_points.append((x, y))
    return data_points

# --- Step 4: Map Pixels to Values ---
def pixel_to_value(y_pixel, axis_labels):
    # Example: Logarithmic scale mapping for Y-axis (CFU/mL)
    y_min, y_max = axis_labels["y_pixel_min"], axis_labels["y_pixel_max"]
    cfu_min, cfu_max = axis_labels["y_min"], axis_labels["y_max"]
    log_cfu = np.log10(cfu_max) - (y_pixel - y_max) * (np.log10(cfu_max) - np.log10(cfu_min)) / (y_max - y_min)
    return 10 ** log_cfu

def pixel_to_time(x_pixel, axis_labels):
    # Linear scale mapping for X-axis (Time in hours)
    x_min, x_max = axis_labels["x_pixel_min"], axis_labels["x_pixel_max"]
    time_min, time_max = axis_labels["x_min"], axis_labels["x_max"]
    time = time_min + (x_pixel - x_min) * (time_max - time_min) / (x_max - x_min)
    return time

# --- Step 4.5: Cluster Data Points by Y-coordinate (different lines/series) ---
def cluster_data_points_by_y(data_points, y_tolerance=10):
    """
    Group data points into different series based on Y-coordinate proximity.
    Points with similar Y values likely belong to the same line/series.
    """
    if not data_points:
        return []
    
    # Sort by Y coordinate
    sorted_points = sorted(data_points, key=lambda p: p[1])
    
    clusters = []
    current_cluster = [sorted_points[0]]
    
    for point in sorted_points[1:]:
        # If Y coordinate is close to the current cluster's average Y, add to cluster
        avg_y = sum(p[1] for p in current_cluster) / len(current_cluster)
        if abs(point[1] - avg_y) <= y_tolerance:
            current_cluster.append(point)
        else:
            # Start a new cluster
            clusters.append(current_cluster)
            current_cluster = [point]
    
    # Add the last cluster
    if current_cluster:
        clusters.append(current_cluster)
    
    # Sort each cluster by X coordinate (time order)
    clusters = [sorted(cluster, key=lambda p: p[0]) for cluster in clusters]
    
    return clusters

# --- Step 5: Save as CSV ---
def save_to_csv(df, output_path):
    df.to_csv(output_path, index=False)
    print(f"Data saved to {output_path}")

# --- Main Workflow ---
def digitize_plot(image_path, axis_labels, output_path):
    # Preprocess
    thresh, original = preprocess_image(image_path)

    # Extract text
    text_data = extract_text(image_path)
    print("Extracted Text:", text_data)

    # Detect data points
    data_points = detect_data_points(thresh)
    print("Detected Data Points:", data_points)

    # Cluster data points into different series/lines
    clusters = cluster_data_points_by_y(data_points, y_tolerance=15)
    print(f"Found {len(clusters)} different series/lines")
    
    # Create a combined dataframe with all series
    all_data = []
    
    for i, cluster in enumerate(clusters, 1):
        series_name = f"Series_{i}"
        
        # Map to values for this cluster
        time_values = [pixel_to_time(x, axis_labels) for (x, y) in cluster]
        cfu_values = [pixel_to_value(y, axis_labels) for (x, y) in cluster]
        
        # Add series identifier to each point
        for j in range(len(cluster)):
            all_data.append({
                "Series": series_name,
                "Time (h)": time_values[j],
                "CFU/mL": cfu_values[j],
                "X_pixel": cluster[j][0],
                "Y_pixel": cluster[j][1]
            })
    
    # Save combined data
    df = pd.DataFrame(all_data)
    save_to_csv(df, output_path)

# --- Example Usage ---
if __name__ == "__main__":
    # Check if image path was provided as command-line argument
    if len(sys.argv) < 2:
        print("Usage: python prototype.py <image_path>")
        print("Example: python prototype.py input_plots/test-1.jpg")
        sys.exit(1)
    
    image_path = sys.argv[1]
    
    # Generate output filename based on input filename
    # Extract the base filename without extension
    input_filename = os.path.basename(image_path)  # e.g., "test-1.jpg"
    input_name = os.path.splitext(input_filename)[0]  # e.g., "test-1"
    
    # Check if file exists and add version number if needed
    base_output_path = f"output_data/{input_name}_extracted"
    output_path = f"{base_output_path}.csv"
    
    version = 2
    while os.path.exists(output_path):
        output_path = f"{base_output_path}_v{version}.csv"
        version += 1
    
    # Axis labels - you need to calibrate these based on your plot's axes
    axis_labels = {
        # Y-axis (CFU/mL) - logarithmic scale
        "y_min": 1e2,       # Minimum CFU/mL value on plot
        "y_max": 1e6,       # Maximum CFU/mL value on plot
        "y_pixel_min": 500, # Y pixel coordinate of minimum value
        "y_pixel_max": 100, # Y pixel coordinate of maximum value
        
        # X-axis (Time in hours) - linear scale
        "x_min": 0,         # Minimum time value on plot (hours)
        "x_max": 24,        # Maximum time value on plot (hours)
        "x_pixel_min": 10,  # X pixel coordinate of minimum value
        "x_pixel_max": 230  # X pixel coordinate of maximum value
    }
    
    print(f"Processing image: {image_path}")
    digitize_plot(image_path, axis_labels, output_path)
