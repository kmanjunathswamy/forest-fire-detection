# app.py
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
MODEL1_PATH = os.path.join("models", "best.pt")
MODEL2_PATH = os.path.join("models", "best2.pt")
TEST_DIR = os.path.join("data", "test")
OUTPUT_MODEL1 = os.path.join("outputs", "model1")
OUTPUT_MODEL2 = os.path.join("outputs", "model2")

os.makedirs(OUTPUT_MODEL1, exist_ok=True)
os.makedirs(OUTPUT_MODEL2, exist_ok=True)

stations = [
    {"position": (0.0, 0.0), "capacity": 1000},
    {"position": (1.0, 0.0), "capacity": 800},
    {"position": (0.0, 1.0), "capacity": 900},
    {"position": (1.0, 1.0), "capacity": 1100},
]
CONF_THRESH = 0.25

st.set_page_config(page_title="🔥 Dual Model Fire Comparison", layout="wide")
st.title("🔥 Forest Fire Detection & Resource Allocation — Model Comparison")

# -------------------------
# Helper: run model
# -------------------------
def run_model(model_path, model_label, output_dir, image_paths, placeholder):
    if not os.path.exists(model_path):
        placeholder.error(f"❌ Model not found at `{model_path}`")
        return None

    optimizer = FireResourceOptimizer(model_path=model_path, station_data=stations, image_scale_km=100)

    results = []
    detected_count, not_detected_count = 0, 0
    station_alloc_totals = [0] * len(stations)
    total_resources_allocated = 0

    status = placeholder.empty()
    status.info(f"🔄 {model_label} Preprocessing started...")

    progress = st.progress(0)

    for i, img_path in enumerate(image_paths):
        time.sleep(0.2)  # simulate UX
        fires = optimizer.detect_fires(img_path, conf_thresh=CONF_THRESH)

        if not fires:
            out_path = os.path.join(output_dir, f"{model_label}_mapped_{i+1}.jpg")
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
            solution = optimizer.solve_transportation(fires)

            # compute per-image allocations and station totals
            img_alloc_total = 0
            for route in solution:
                alloc = int(round(route.get("resources", 0)))
                img_alloc_total += alloc
                station_idx = route.get("station_idx")
                if station_idx is not None and 0 <= station_idx < len(station_alloc_totals):
                    station_alloc_totals[station_idx] += alloc
            total_resources_allocated += img_alloc_total

            # compute nearest station (smallest distance_km among routes)
            nearest_station_info = None
            if solution:
                nearest_route = min(solution, key=lambda r: r.get("distance_km", float("inf")))
                nearest_station_info = {
                    "station_idx": nearest_route.get("station_idx"),
                    "distance_km": nearest_route.get("distance_km"),
                }

            solution_sorted = sorted(solution, key=lambda x: x.get("distance_km", float("inf")))
            alloc_lines = [
                f"S{r.get('station_idx')}→F{r.get('fire_idx')} "
                f"({r.get('distance_km', 0):.1f} km, R={int(round(r.get('resources', 0)))})"
                for r in solution_sorted
            ]

            out_path = os.path.join(output_dir, f"{model_label}_mapped_{i+1}.jpg")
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
    status.success(f"✅ {model_label} Processing complete")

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
# UI: run buttons
# -------------------------
col1, col2 = st.columns(2)
with col1:
    placeholder1 = st.empty()
    if st.button("🚀 Run Model 1"):
        st.session_state.model1_out = run_model(MODEL1_PATH, "Model1", OUTPUT_MODEL1, image_paths, placeholder1)
with col2:
    placeholder2 = st.empty()
    if st.button("🚀 Run Model 2"):
        st.session_state.model2_out = run_model(MODEL2_PATH, "Model2", OUTPUT_MODEL2, image_paths, placeholder2)

# -------------------------
# Show results: 8 images per row (4 left Model1, divider, 4 right Model2) with details including nearest station
# -------------------------
if st.session_state.get("model1_out") and st.session_state.get("model2_out"):
    st.markdown("---")

    # Headings row
    cols_head = st.columns([4, 0.06, 4])
    with cols_head[0]:
        st.markdown("## Model1 (80-10-10)")
    with cols_head[2]:
        st.markdown("## Model2 (70-15-15)")

    results1 = st.session_state.model1_out["results"]
    results2 = st.session_state.model2_out["results"]

    chunk = 4
    max_len = max(len(results1), len(results2))

    for start in range(0, max_len, chunk):
        cols = st.columns([1, 1, 1, 1, 0.06, 1, 1, 1, 1])

        # Left: Model1 images
        for j in range(chunk):
            idx = start + j
            with cols[j]:
                if idx < len(results1):
                    item = results1[idx]
                    st.image(item["img_rgb"], caption=f"{item['filename']}", use_container_width=True)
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
                    st.write("")

        # Divider (visual vertical line)
        with cols[4]:
            st.markdown(
                """
                <div style='height:100%; margin:0 auto; border-left:3px solid #ddd;'></div>
                """,
                unsafe_allow_html=True,
            )

        # Right: Model2 images
        for j in range(chunk):
            idx = start + j
            with cols[5 + j]:
                if idx < len(results2):
                    item = results2[idx]
                    st.image(item["img_rgb"], caption=f"{item['filename']}", use_container_width=True)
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
                    st.write("")

    # -------------------------
    # Final Summary & Analysis
    # -------------------------
    st.markdown("---")
    st.subheader("📊 Summary & Analysis")

    out1 = st.session_state.model1_out
    out2 = st.session_state.model2_out

    sum_col1, sum_col2 = st.columns(2)
    with sum_col1:
        st.markdown("### Model 1 Summary")
        st.markdown(f"- Total images: **{len(out1['results'])}**")
        st.markdown(f"- Fires detected: **{out1['detected']}**")
        st.markdown(f"- No fire: **{out1['not_detected']}**")
        st.markdown(f"- Accuracy: **{out1['accuracy']:.2f}%**")
        st.markdown(f"- Total resources allocated: **{out1['total_alloc']}**")
        st.markdown(f"- Station allocation totals: **{out1['station_alloc_totals']}**")

    with sum_col2:
        st.markdown("### Model 2 Summary")
        st.markdown(f"- Total images: **{len(out2['results'])}**")
        st.markdown(f"- Fires detected: **{out2['detected']}**")
        st.markdown(f"- No fire: **{out2['not_detected']}**")
        st.markdown(f"- Accuracy: **{out2['accuracy']:.2f}%**")
        st.markdown(f"- Total resources allocated: **{out2['total_alloc']}**")
        st.markdown(f"- Station allocation totals: **{out2['station_alloc_totals']}**")

    # quick comparative analysis
    st.markdown("### 🔍 Quick Comparative Analysis")
    if out1["accuracy"] > out2["accuracy"]:
        st.success(f"✅ Model1 more accurate ({out1['accuracy']:.2f}% vs {out2['accuracy']:.2f}%)")
    elif out2["accuracy"] > out1["accuracy"]:
        st.success(f"✅ Model2 more accurate ({out2['accuracy']:.2f}% vs {out1['accuracy']:.2f}%)")
    else:
        st.info("ℹ️ Both models have the same accuracy.")

    if out1["total_alloc"] > out2["total_alloc"]:
        st.warning(f"⚠️ Model1 allocated more resources ({out1['total_alloc']} vs {out2['total_alloc']}).")
    elif out2["total_alloc"] > out1["total_alloc"]:
        st.warning(f"⚠️ Model2 allocated more resources ({out2['total_alloc']} vs {out1['total_alloc']}).")
    else:
        st.info("ℹ️ Both models allocated the same amount of resources.")
