import argparse
import numpy as np
import pandas as pd


def generate_wim_dataset(n_vehicles: int, seed: int = 42, out_dir: str = ".") -> None:
    rng = np.random.default_rng(seed)

    # 7-day window starting 2026-12-01 UTC
    start_ts = pd.Timestamp("2026-12-01 00:00:00", tz="UTC")
    total_seconds = 7 * 24 * 3600

    # Pool of 1,500 repeating trucks + cars (creates realistic repeat offenders)
    state_codes = ["MH", "GJ", "KA", "DL", "TN"]
    plate_pool = np.array([
        f"{rng.choice(state_codes)}{rng.integers(1, 50):02d}"
        f"{''.join(rng.choice(list('ABCDEFGHJKLMNPQRSTUVWXYZ'), size=2))}"
        f"{rng.integers(1000, 9999)}"
        for _ in range(1500)
    ])

    # Vehicle classes: 2-axle (cars/light), 3-axle, 5-axle
    classes = np.array(["2-axle", "3-axle", "5-axle"])
    class_probs = [0.60, 0.25, 0.15]
    declared_class = rng.choice(classes, size=n_vehicles, p=class_probs)
    declared_axles = np.where(
        declared_class == "2-axle", 2, np.where(declared_class == "3-axle", 3, 5)
    )

    # Base lanes (1-4) and entry times sorted per lane
    lanes = rng.integers(1, 5, size=n_vehicles)
    # Create realistic spacing between vehicles in the same lane (3 to 20 seconds apart)
    vehicle_order = np.argsort(lanes, kind="mergesort")
    lanes = lanes[vehicle_order]
    declared_class = declared_class[vehicle_order]
    declared_axles = declared_axles[vehicle_order]

    inter_vehicle_gap_s = rng.exponential(scale=8.0, size=n_vehicles) + 1.5
    entry_offsets_s = np.zeros(n_vehicles, dtype=np.float64)
    for lane in range(1, 5):
        mask = lanes == lane
        # Scale time so 7 days are filled evenly regardless of n_vehicles
        raw_cumsum = np.cumsum(inter_vehicle_gap_s[mask])
        entry_offsets_s[mask] = raw_cumsum * (total_seconds / raw_cumsum[-1])

    entry_ms = np.int64(start_ts.value // 10**6) + np.int64(entry_offsets_s * 1000)

    # Speed (km/h) and base gross weight (kg) by declared class
    speeds = np.clip(rng.normal(loc=78.0, scale=12.0, size=n_vehicles), 40.0, 120.0)
    base_weight = np.where(
        declared_axles == 2,
        rng.normal(1800, 350, n_vehicles),
        np.where(
            declared_axles == 3,
            rng.normal(22000, 4500, n_vehicles),
            rng.normal(34000, 6000, n_vehicles),
        ),
    )
    base_weight = np.clip(base_weight, 900, 55000)

    # Assign plates from pool
    plates = rng.choice(plate_pool, size=n_vehicles)

    # --- Inject Fraud 1: Phantom-Axle (Lift-Axle) Overloads ---
    # 3-axle and 5-axle trucks that physically drop 1 axle while carrying extra weight
    eligible_phantom = (declared_axles >= 3) & (rng.random(n_vehicles) < 0.08)
    actual_axles = np.where(eligible_phantom, declared_axles - 1, declared_axles)
    base_weight = np.where(eligible_phantom, base_weight * 1.22, base_weight)

    # --- Inject Fraud 2: Lane Straddlers (Lane 2 & Lane 3 pairs) ---
    # Select ~1.5% of heavy trucks in lane 2 to straddle into lane 3
    straddle_mask = (lanes == 2) & (declared_axles >= 3) & (rng.random(n_vehicles) < 0.03)
    n_straddlers = int(straddle_mask.sum())

    # Duplicate straddlers into lane 3 with half weight and tiny timestamp jitter
    s_entry_ms = entry_ms[straddle_mask] + rng.integers(-90, 91, size=n_straddlers)
    s_lanes = np.full(n_straddlers, 3, dtype=np.int64)
    s_speeds = speeds[straddle_mask] + rng.uniform(-1.5, 1.5, size=n_straddlers)
    s_actual_axles = actual_axles[straddle_mask]
    s_declared_class = declared_class[straddle_mask]
    s_weight = base_weight[straddle_mask] * 0.50
    s_plates = plates[straddle_mask]

    # Halve the original lane 2 straddler weight so the pair sums to the true overload
    base_weight[straddle_mask] *= 0.50

    # Combine normal + straddler shadow vehicles
    all_entry_ms = np.concatenate([entry_ms, s_entry_ms])
    all_lanes = np.concatenate([lanes, s_lanes])
    all_speeds = np.concatenate([speeds, s_speeds])
    all_actual_axles = np.concatenate([actual_axles, s_actual_axles])
    all_declared_class = np.concatenate([declared_class, s_declared_class])
    all_weight = np.concatenate([base_weight, s_weight])
    all_plates = np.concatenate([plates, s_plates])

    total_vehicles = len(all_entry_ms)

    # --- Expand vehicles into individual axle hits (loop_events.csv) ---
    veh_idx = np.repeat(np.arange(total_vehicles), all_actual_axles)
    axle_num = np.concatenate([np.arange(k) for k in all_actual_axles])

    # Physical inter-axle spacing: 2.8m to 4.2m between consecutive axles
    spacing_m = rng.uniform(2.8, 4.2, size=len(veh_idx))
    speed_mps = all_speeds[veh_idx] / 3.6
    # Cumulative time offset from vehicle's first axle
    axle_dt_ms = np.where(axle_num == 0, 0, np.int64((spacing_m / speed_mps) * 1000))

    # Build cumulative axle offset per vehicle using group difference trick
    cum_dt = np.cumsum(axle_dt_ms)
    first_idx = np.zeros(total_vehicles, dtype=np.int64)
    first_idx[1:] = np.cumsum(all_actual_axles[:-1])
    reset_vals = np.repeat(cum_dt[first_idx] - axle_dt_ms[first_idx], all_actual_axles)
    event_ms = all_entry_ms[veh_idx] + (cum_dt - reset_vals)

    axle_lanes = all_lanes[veh_idx]
    axle_speeds = np.round(all_speeds[veh_idx] + rng.normal(0, 0.4, size=len(veh_idx)), 2)

    # Distribute gross weight across axles with slight noise
    axle_weights = (all_weight[veh_idx] / all_actual_axles[veh_idx]) * rng.normal(
        1.0, 0.08, size=len(veh_idx)
    )

    # --- Inject Sensor Calibration Drift ---
    # Lane 1 reads ~6% lighter than true weight; Lane 4 reads ~5% heavier
    lane_drift = np.where(axle_lanes == 1, 0.94, np.where(axle_lanes == 4, 1.05, 1.00))
    axle_weights = np.round(np.clip(axle_weights * lane_drift, 150, 18000), 1)

    sensor_health = (rng.random(len(veh_idx)) < 0.015).astype(np.int8)

    loop_df = pd.DataFrame({
        "event_ts": pd.to_datetime(event_ms, unit="ms", utc=True),
        "lane_id": axle_lanes.astype(np.int8),
        "axle_weight_kg": axle_weights,
        "speed_kmh": axle_speeds,
        "sensor_health_flag": sensor_health,
    }).sort_values(["lane_id", "event_ts"]).reset_index(drop=True)

    # --- Build ANPR Camera Reads (anpr_reads.csv) with Clock Drift & Dirty Plates ---
    # Clock lags by 400ms at night up to ~2600ms during peak afternoon heat (hour 14)
    hour_of_day = ((all_entry_ms // 3600_000) % 24).astype(np.float64)
    thermal_drift_ms = 400 + 2200 * np.exp(-0.5 * ((hour_of_day - 14.0) / 4.0) ** 2)
    cam_lag_ms = np.int64(thermal_drift_ms + rng.normal(0, 120, size=total_vehicles))
    cam_ms = all_entry_ms + np.clip(cam_lag_ms, 150, 3200)

    # Dirty the OCR plates: lowercase, stray spaces, '0' -> 'O', and 2% missing reads
    dirty_plates = all_plates.copy()
    miss_mask = rng.random(total_vehicles) < 0.02
    ocr_swap_mask = rng.random(total_vehicles) < 0.06
    lower_mask = rng.random(total_vehicles) < 0.08
    space_mask = rng.random(total_vehicles) < 0.05

    dirty_plates = np.where(ocr_swap_mask, np.char.replace(dirty_plates, "0", "O"), dirty_plates)
    dirty_plates = np.where(lower_mask, np.char.lower(dirty_plates), dirty_plates)
    dirty_plates = np.where(space_mask, np.char.add(" ", np.char.add(dirty_plates, " ")), dirty_plates)
    dirty_plates = dirty_plates.astype(object)
    dirty_plates[miss_mask] = np.nan

    anpr_df = pd.DataFrame({
        "cam_ts": pd.to_datetime(cam_ms, unit="ms", utc=True),
        "lane_id": all_lanes.astype(np.int8),
        "plate_number": dirty_plates,
        "vehicle_class_declared": all_declared_class,
    }).sort_values("cam_ts").reset_index(drop=True)

    loop_path = f"{out_dir}/loop_events.csv"
    anpr_path = f"{out_dir}/anpr_reads.csv"
    loop_df.to_csv(loop_path, index=False)
    anpr_df.to_csv(anpr_path, index=False)

    print(f"Done! Generated files in '{out_dir}':")
    print(f"  loop_events.csv : {len(loop_df):,} rows (axle hits)")
    print(f"  anpr_reads.csv  : {len(anpr_df):,} rows (camera reads)")
    print("\nGround Truth Injected (use this to check your Pandas solution):")
    print(f"  Phantom-axle trucks : {int(eligible_phantom.sum()):,}")
    print(f"  Lane-straddle pairs : {n_straddlers:,} (Lane 2 <-> Lane 3)")
    print("  Sensor calibration  : Lane 1 reads -6% | Lane 4 reads +5%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate WIM synthetic datasets.")
    parser.add_argument(
        "--scale",
        choices=["200k", "2m"],
        default="200k",
        help="Target approximate size of loop_events.csv (default: 200k)",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Average ~2.7 axles per vehicle
    n_vehicles = 74_000 if args.scale == "200k" else 740_000
    generate_wim_dataset(n_vehicles=n_vehicles, seed=args.seed)

