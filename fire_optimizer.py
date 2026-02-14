import cv2
import numpy as np
from pulp import *
from ultralytics import YOLO
import matplotlib.pyplot as plt
import os
import glob

class FireResourceOptimizer:
    def __init__(self, model_path, station_data, image_scale_km=100):
        self.model = YOLO(model_path)
        self.stations = station_data
        self.image_scale_km = image_scale_km  # Assume full image diagonal = image_scale_km in km

    def detect_fires(self, img_path, conf_thresh=0.3):
        results = self.model.predict(img_path, conf=conf_thresh, imgsz=640)
        fires = []

        for result in results:
            if result.boxes:
                for box, conf in zip(result.boxes.xywhn.cpu().numpy(), result.boxes.conf.cpu().numpy()):
                    x, y, w, h = box
                    fires.append({
                        'position': (float(x), float(y)),
                        'size': (float(w), float(h)),
                        'intensity': float(w * h * conf),
                        'confidence': float(conf)
                    })
        return fires

    def solve_transportation(self, fires):
        prob = LpProblem("Fire_Resource_Allocation", LpMinimize)

        routes = [(s_idx, f_idx) for s_idx in range(len(self.stations))
                                    for f_idx in range(len(fires))]
        x = LpVariable.dicts("Route", routes, lowBound=0, cat='Continuous')

        prob += lpSum([
            fires[f_idx]['intensity'] *
            self._calculate_distance_km(self.stations[s_idx], fires[f_idx]) *
            x[(s_idx, f_idx)]
            for s_idx, f_idx in routes
        ])

        for s_idx in range(len(self.stations)):
            prob += lpSum(x[(s_idx, f_idx)] for f_idx in range(len(fires))) <= self.stations[s_idx]['capacity']

        for f_idx in range(len(fires)):
            prob += lpSum(x[(s_idx, f_idx)] for s_idx in range(len(self.stations))) >= fires[f_idx]['intensity'] * 100

        prob.solve(PULP_CBC_CMD(msg=False))

        solution = []
        for route in routes:
            var = x[route]
            if var.varValue is not None and var.varValue > 1e-3:
                solution.append({
                    'station_idx': route[0],
                    'fire_idx': route[1],
                    'resources': var.varValue,
                    'distance_km': self._calculate_distance_km(
                        self.stations[route[0]], fires[route[1]])
                })
        return sorted(solution, key=lambda x: x['resources'], reverse=True)

    def _calculate_distance_km(self, station, fire):
        norm_dist = np.hypot(station['position'][0] - fire['position'][0],
                             station['position'][1] - fire['position'][1])
        return norm_dist * self.image_scale_km

    def _offset_label_position(self, x, y, img_width, img_height, label_width=60, label_height=20):
        offset_x = 10 if x < img_width / 2 else -label_width
        offset_y = 20 if y < img_height / 2 else -label_height
        return (x + offset_x, y + offset_y)

    def visualize_solution(self, img_path, fires, solution, output_path):
        img = cv2.imread(img_path)
        h, w = img.shape[:2]

        station_pixels = [(int(s['position'][0] * w), int(s['position'][1] * h)) for s in self.stations]
        fire_pixels = [(int(f['position'][0] * w), int(f['position'][1] * h)) for f in fires]

        for s_pix in station_pixels:
            for f_pix in fire_pixels:
                cv2.line(img, s_pix, f_pix, (180, 180, 180), 1, lineType=cv2.LINE_AA)

        if solution:
            max_resource = max(route['resources'] for route in solution)
            for route in solution:
                s_idx = route['station_idx']
                f_idx = route['fire_idx']
                color = (0, 255, 0) if route == solution[0] else (0, 0, 255)
                thickness = int(2 + 5 * (route['resources'] / max_resource))
                cv2.line(img,
                         station_pixels[s_idx],
                         fire_pixels[f_idx],
                         color, thickness, lineType=cv2.LINE_AA)

        font = cv2.FONT_HERSHEY_COMPLEX
        font_scale = 0.7
        font_thickness = 2

        for idx, pos in enumerate(fire_pixels):
            label_pos = self._offset_label_position(pos[0], pos[1], w, h)
            cv2.putText(img, f"F{idx}", label_pos, font, font_scale, (0, 165, 255), font_thickness, lineType=cv2.LINE_AA)

        for idx, pos in enumerate(station_pixels):
            label_pos = self._offset_label_position(pos[0], pos[1], w, h)
            cv2.putText(img, f"S{idx}", label_pos, font, font_scale, (255, 255, 0), font_thickness, lineType=cv2.LINE_AA)

        legend_texts = [
            ("All Paths (Gray)", (180, 180, 180)),
            ("Primary Route (Green)", (0, 255, 0)),
            ("Other Optimal (Red)", (0, 0, 255))
        ]
        y_offset = h - 100
        for text, color in legend_texts:
            cv2.putText(img, text, (10, y_offset), font, font_scale, color, font_thickness, lineType=cv2.LINE_AA)
            y_offset += 40

        cv2.imwrite(output_path, img)
        return img


# ================================
# ✅ Usage Example for First 10 Images
# ================================
if __name__ == "__main__":
    stations = [
        {'position': (0.0, 0.0), 'capacity': 1000},
        {'position': (1.0, 0.0), 'capacity': 800},
        {'position': (0.0, 1.0), 'capacity': 900},
        {'position': (1.0, 1.0), 'capacity': 1100},
    ]

    optimizer = FireResourceOptimizer(
        model_path='models/best.pt',
        station_data=stations,
        image_scale_km=100
    )

    test_image_dir ="data/test"
    image_paths = sorted(glob.glob(os.path.join(test_image_dir, "*.jpg")))[2:10]

    for idx, img_path in enumerate(image_paths):
        print(f"\n📷 Processing Image {idx + 1}: {os.path.basename(img_path)}")
        fires = optimizer.detect_fires(img_path)

        if not fires:
            print("❌ No fires detected.")
            continue

        solution = optimizer.solve_transportation(fires)

        print("\n--- All Station → Fire Distances ---")
        for s_idx, station in enumerate(stations):
            for f_idx, fire in enumerate(fires):
                dist_km = optimizer._calculate_distance_km(station, fire)
                print(f"Station {s_idx} → Fire {f_idx} | Distance: {dist_km:.2f} km")

        print("\n--- Optimal (Closest) Paths ---")
        for path in solution:
            print(f"Station {path['station_idx']} → Fire {path['fire_idx']} | Distance: {path['distance_km']:.2f} km")

        output_path = f'outputs/optimized_path_{idx + 1}.jpg'
        optimized_img = optimizer.visualize_solution(img_path, fires, solution, output_path)

        plt.figure(figsize=(20, 10))
        plt.imshow(cv2.cvtColor(optimized_img, cv2.COLOR_BGR2RGB))
        plt.axis('off')
        plt.title(f'Fire Resource Allocation - Image {idx + 1}')
        plt.show()
