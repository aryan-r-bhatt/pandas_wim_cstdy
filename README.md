# Pandas Case Study: Highway WIM Data

A vectorized Pandas practice case study using synthetic toll-plaza Weigh-in-Motion (WIM) sensor logs and ANPR camera reads (200k rows by default, scalable to 2M). The constraint is to solve all five tasks without row-wise loops (`iterrows()`, `itertuples()`, or `apply(axis=1)`).

## Files

```text
pandas_wim_cstdy/
├── data/
│   ├── anpr_reads.csv       # Generated camera reads
│   └── loop_events.csv      # Generated axle-sensor events
├── generate_wim_data.py     # Synthetic data generator
└── pipeline.py              # Solution script (Tasks 1–5)
```

## Setup & Run

```bash
python generate_wim_data.py --scale 200k
python pipeline.py
```

Add `data/*.csv` to `.gitignore` to avoid committing generated CSV files.

## Data Schema

### `data/loop_events.csv`
One row per axle hit on the road sensor.

| Column | Description |
| :--- | :--- |
| `event_ts` | Millisecond UTC timestamp of the axle hit |
| `lane_id` | Integer `1` to `4` |
| `axle_weight_kg` | Measured weight on that single axle |
| `speed_kmh` | Vehicle speed at the axle hit |
| `sensor_health_flag` | `0` (ok) or `1` (noisy reading) |

### `data/anpr_reads.csv`
One row per overhead camera capture.

| Column | Description |
| :--- | :--- |
| `cam_ts` | Camera timestamp (lags behind `event_ts`) |
| `lane_id` | Integer `1` to `4` |
| `plate_number` | Uncleaned plate string (whitespace, casing, `O`/`0` swaps, occasional `NaN`) |
| `vehicle_class_declared` | Registered class: `2-axle`, `3-axle`, or `5-axle` |

## Tasks (`pipeline.py`)

1. **Reconstruct vehicles:** Group individual axle rows in `loop_events.csv` into `vehicle_id`s using `sort_values`, `.shift()`, `.diff()`, and `.cumsum()`. Convert time gaps to distance ($\text{speed} \times \Delta t$) and start a new vehicle when the gap exceeds 14 m or `lane_id` changes. Aggregate to one row per vehicle (`entry_ts`, `exit_ts`, `lane_id`, `axle_count`, `gross_weight_kg`, `avg_speed_kmh`, `max_single_axle_kg`).
2. **Detect lane straddlers:** Find pairs of vehicles in adjacent lanes (`abs(lane_a - lane_b) == 1`) with `entry_ts` within 250 ms, identical `axle_count`, and speed within 3 km/h using `pd.merge_asof` (no cross-join). Flag both rows and record `combined_weight_kg`.
3. **Align camera clock:** Clean `plate_number`, then join `vehicles_df` (left) to `anpr_df` (right) with `pd.merge_asof` (`by='lane_id'`, `direction='forward'`, `tolerance='3.5s'`). Compute `clock_lag_ms` in numeric milliseconds, resample hourly across 7 days (168 hours), and check for smooth thermal drift vs. discrete NTP resets using 24-hour autocorrelation, max hourly diff relative to total range, and daily peak hour.
4. **Declared vs. actual audit:** Identify vehicles registered as 3-axle or 5-axle that trigger fewer physical axles while exceeding legal weight limits. Rank the top 20 plates by total excess weight alongside average crossing speed.
5. **Sensor calibration check:** Using non-straddling 2-axle vehicles as a baseline, compare each lane's hourly median weight against the plaza-wide median. Apply a correction factor to lanes deviating beyond ±4% (`[0.96, 1.04]`) and re-run the top 20 ranking to check how many entries change.
