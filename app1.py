# app1.py
import sys
import os
import glob
import cv2
import streamlit as st
import time

# allow import from project root
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
try:
    from fire_optimizer import FireResourceOptimizer
except ImportError:
    st.error("❌ Failed to import FireResourceOptimizer. Make sure fire_optimizer.py is in the project root.")
    st.stop()

# -------------------------
# Config
# -------------------------
MODEL_PATH = os.path.join("models", "best.pt")  # change to best2.pt if needed
TEST_DIR = os.path.join("data", "test")
OUTPUT_DIR = os.path.join("outputs", "single_model")

os.makedirs(OUTPUT_DIR, exist_ok=True)

stations = [
    {"position": (0.0, 0.0), "capacity": 1000},
    {"position": (1.0, 0.0), "capacity": 800},
    {"position": (0.0, 1.0), "capacity": 900},
    {"position": (1.0, 1.0), "capacity": 1100},
]
CONF_THRESH = 0.25

st.set_page_config(page_title="🔥 Single Model Fire Detection", layout="wide")
st.title("🔥 Forest Fire Detection & Resource Allocation — Single Model")

# -------------------------
# Helper: run model
# -------------------------
def run_model(model_path, output_dir, image_paths, placeholder):
    if not os.path.exists(model_path):
        placeholder.error(f"❌ Model not found at `{model_path}`")
        return None

    optimizer = FireResourceOptimizer(model_path=model_path, station_data=stations, image_scale_km=100)

    results = []
    detected_count = 0
    not_detected_count = 0
    station_alloc_totals = [0] * len(stations)
    total_resources_allocated = 0

    status = placeholder.empty()
    status.info("🔄 Processing started...")

    progress = st.progress(0)

    for i, img_path in enumerate(image_paths):
        time.sleep(0.2)  # simulate UX
        fires = optimizer.detect_fires(img_path, conf_thresh=CONF_THRESH)

        if not fires:
            # no fires detected
            out_path = os.path.join(output_dir, f"mapped_{i+1}.jpg")
            img_bgr = optimizer.visualize_solution(img_path, [], [], out_path)
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            results.append({
                "img_rgb": img_rgb,
                "filename": os.path.basename(img_path),
                "detected": False,
                "alloc_lines": [],
                "img_alloc_total": 0,
                "nearest_station": None,
            })
            not_detected_count += 1
        else:
            detected_count += 1
            solution = optimizer.solve_transportation(fires) or []

            # compute per-image allocation totals and station totals
            img_alloc_total = 0
            for route in solution:
                alloc = int(round(route.get("resources", 0)))
                img_alloc_total += alloc
                station_idx = route.get("station_idx")
                if station_idx is not None and 0 <= station_idx < len(station_alloc_totals):
                    station_alloc_totals[station_idx] += alloc
            total_resources_allocated += img_alloc_total

            # nearest station (route with smallest distance_km)
            nearest_station_info = None
            if solution:
                nearest_route = min(solution, key=lambda r: r.get("distance_km", float("inf")))
                nearest_station_info = {
                    "station_idx": nearest_route.get("station_idx"),
                    "distance_km": nearest_route.get("distance_km"),
                }

            solution_sorted = sorted(solution, key=lambda x: x.get("distance_km", float("inf")))
            alloc_lines = [
                f"S{r.get('station_idx')}→F{r.get('fire_idx')} ({r.get('distance_km', 0):.1f} km, R={int(round(r.get('resources', 0)))})"
                for r in solution_sorted
            ]

            out_path = os.path.join(output_dir, f"mapped_{i+1}.jpg")
            mapped_bgr = optimizer.visualize_solution(img_path, fires, solution, out_path)
            mapped_rgb = cv2.cvtColor(mapped_bgr, cv2.COLOR_BGR2RGB)

            results.append({
                "img_rgb": mapped_rgb,
                "filename": os.path.basename(img_path),
                "detected": True,
                "alloc_lines": alloc_lines,
                "img_alloc_total": img_alloc_total,
                "nearest_station": nearest_station_info,
            })

        progress.progress((i + 1) / len(image_paths))

    progress.empty()
    status.success("✅ Processing complete")

    accuracy = (detected_count / len(results) * 100) if results else 0.0
    return {
        "results": results,
        "detected": detected_count,
        "not_detected": not_detected_count,
        "total_alloc": total_resources_allocated,
        "station_alloc_totals": station_alloc_totals,
        "accuracy": accuracy,
    }

# -------------------------
# Get test images
# -------------------------
exts = ["*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"]
image_paths = []
for ext in exts:
    image_paths.extend(glob.glob(os.path.join(TEST_DIR, ext)))
image_paths = sorted(image_paths)

if not image_paths:
    st.warning("⚠️ No test images found in `data/test/`.")
    st.stop()

# -------------------------
# UI
# -------------------------
placeholder = st.empty()
if st.button("🚀 Run Model"):
    st.session_state.model_out = run_model(MODEL_PATH, OUTPUT_DIR, image_paths, placeholder)

# -------------------------
# Show results in grid (5 images per row) with nearest station & details
# -------------------------
if "model_out" in st.session_state:
    st.markdown("---")
    st.subheader("🖼 Results")

    results = st.session_state.model_out["results"]

    # grid: 5 images per row
    per_row = 5
    for i in range(0, len(results), per_row):
        cols = st.columns(per_row)
        for j, col in enumerate(cols):
            idx = i + j
            with col:
                if idx < len(results):
                    item = results[idx]
                    st.image(item["img_rgb"], caption=item["filename"], use_container_width=True)
                    status_text = "🔥 Fire detected" if item["detected"] else "✅ No fire"
                    st.markdown(f"**Status:** {status_text}")
                    st.markdown(f"**Resources (image):** {item.get('img_alloc_total', 0)}")
                    nearest = item.get("nearest_station")
                    if nearest:
                        st.markdown(f"**Nearest station:** S{nearest.get('station_idx')} ({nearest.get('distance_km', 0):.1f} km)")
                    else:
                        st.markdown("**Nearest station:** N/A")
                    if item["alloc_lines"]:
                        st.markdown("**Allocations:**")
                        for line in item["alloc_lines"]:
                            st.markdown(f"- {line}")
                else:
                    # keep layout consistent
                    st.write("")

    # -------------------------
    # Final Summary
    # -------------------------
    st.markdown("---")
    out = st.session_state.model_out
    st.subheader("📊 Summary")
    st.markdown(f"- Total images: **{len(out['results'])}**")
    st.markdown(f"- Fires detected: **{out['detected']}**")
    st.markdown(f"- No fire: **{out['not_detected']}**")
    st.markdown(f"- Accuracy: **{out['accuracy']:.2f}%**")
    st.markdown(f"- Total resources allocated: **{out['total_alloc']}**")
    st.markdown(f"- Station allocation totals: **{out['station_alloc_totals']}**")
