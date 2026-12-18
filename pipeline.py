# %% Import libs
import pandas as pd
import numpy as np
import time
from pathlib import Path

# %% Load data
def load_data(data_dir: str = r"path") -> tuple[pd.DataFrame,pd.DataFrame]:

    base_path = Path(__file__).resolve().parent / data_dir
    loop_df = pd.read_csv(base_path / "loop_events.csv")
    anpr_df = pd.read_csv(base_path / 'anpr_reads.csv')

    loop_df['event_ts'] = pd.to_datetime(loop_df['event_ts'],errors='coerce',format='ISO8601')
    anpr_df['cam_ts'] = pd.to_datetime(anpr_df['cam_ts'],errors='coerce',format='ISO8601')

    return loop_df, anpr_df

rtnval = load_data(r'data')
loop_df = rtnval[0]
anpr_df = rtnval[1]

#%%
pd.reset_option("display.max_rows")
pd.reset_option("display.max_colwidth")

# %%
def task1_reconstruct_vehicles(loop_df: pd.DataFrame) -> pd.DataFrame:
    loop_df['dist'] = ((loop_df.groupby('lane_id')['event_ts'].diff().dt.total_seconds() / 3600 ) * loop_df['speed_kmh']) * 1000

    loop_df['vehicle_id'] = np.nan
    mask = (loop_df['dist'] > 14) | (loop_df['dist'].isna())
    unq_num = loop_df[mask]['vehicle_id'].size

    loop_df.loc[mask,'vehicle_id'] = pd.RangeIndex(start=1,stop=unq_num+1,step=1)

    loop_df['vehicle_id'] = loop_df['vehicle_id'].ffill() 
    loop_df['vehicle_id'] = loop_df['vehicle_id'].astype('int32')

    new_loopdf = pd.DataFrame(index=loop_df['vehicle_id'].unique())
    new_loopdf.index.name = "vehicle_id"

    vehicle_grpby = loop_df.groupby('vehicle_id')

    new_loopdf['entry_ts'] = vehicle_grpby['event_ts'].first()
    new_loopdf['exit_ts'] = vehicle_grpby['event_ts'].last()
    new_loopdf['lane_id'] = vehicle_grpby['lane_id'].first()
    new_loopdf['axle_count'] = vehicle_grpby['event_ts'].count()
    new_loopdf['gross_weight_kg'] = vehicle_grpby['axle_weight_kg'].sum()
    new_loopdf['avg_speed_kmh'] = vehicle_grpby['speed_kmh'].mean()
    new_loopdf['max_single_axle_kg'] = vehicle_grpby['axle_weight_kg'].max() 

    return new_loopdf


# %%
def task2_detect_straddlers(new_loopdf: pd.DataFrame) -> pd.DataFrame:
    left = new_loopdf.sort_values(by='entry_ts')
    right = new_loopdf.sort_values(by='entry_ts')

    right['match_lane'] = right['lane_id'] + 1

    lane_straddle_index = pd.merge_asof(left,right,on='entry_ts',left_by=['lane_id','axle_count'],right_by=['match_lane','axle_count'],tolerance=pd.Timedelta('250ms'),direction='nearest').dropna(subset=['lane_id_y']).index

    new_loopdf['is_straddle_suspect'] = False
    new_loopdf.loc[lane_straddle_index,'is_straddle_suspect'] = True

    return new_loopdf


# %%

def task3_align_camera_clock(new_loopdf:pd.DataFrame,anpr_df: pd.DataFrame) -> pd.DataFrame:
    anpr_df['plate_number'] = anpr_df['plate_number'].str.upper().str.strip()

    anpr_df['plate_number'] = anpr_df['plate_number'].str[:-4] + anpr_df['plate_number'].str[-4:].str.replace({'O':'0'})
    anpr_df = anpr_df.dropna(subset=['plate_number'])

    anpr_df = anpr_df.sort_values(by='cam_ts')

    merged = pd.merge_asof(new_loopdf.sort_values(by='entry_ts'),anpr_df,left_on='entry_ts',right_on='cam_ts',by='lane_id',direction='forward',tolerance=pd.Timedelta('3.5 sec'))

    merged['clock_lag_ms'] = (merged['cam_ts'] - merged['entry_ts']).dt.total_seconds()

    lag_anls = merged.copy()
    lag_anls['hour_ts'] = lag_anls['entry_ts'].dt.hour
    lag_anls['cum_hours'] = (lag_anls['entry_ts'].dt.day - 1) * 24 + lag_anls['entry_ts'].dt.hour

    hourly_median = lag_anls.groupby(['cum_hours'])['clock_lag_ms'].median()
    corr = hourly_median.autocorr(lag=23)

    if corr >= 0.90:
        print("There is a Very Strong Correlation between time of day and clock timing error, indicating that peak afternoon heat very strongly affects the clock accuracy.")
    elif corr >= 0.80 & corr < 0.90:
        print("There is Strong Correlation between time of day and clock timing erorr, indicating that peak afternoon heat strongly affects the clock accuracy")
    else:
        print("The Correlation is between time of day and clock timing error is not strong enough.")

    return merged,corr


def task4_phantom_axle_audit(merged: pd.DataFrame, ) -> pd.DataFrame:
    merged = merged.rename(columns={'vehicle_class_declared' : 'vehicle_class_declared(axle)'})

    merged['vehicle_class_declared(axle)'] = merged['vehicle_class_declared(axle)'].str[0].astype('UInt8')

    merged['legal_limit'] = merged['vehicle_class_declared(axle)'].map({2:19000,3:28000,4:36000,5:43000,6:49000})

    # phantom axle fraudsters
    axle_offenders = merged[~(merged['axle_count'] == merged['vehicle_class_declared(axle)'])]
    axle_offenders['excess_weight'] = axle_offenders['gross_weight_kg'] - axle_offenders['legal_limit']
    axle_offenders.loc[axle_offenders['excess_weight'] < 0,'excess_weight'] = np.nan

    offenders_byaxle_count = axle_offenders['plate_number'].value_counts()

    top20_weight_offenders = axle_offenders[axle_offenders['plate_number'].isin(offenders_byaxle_count.index)].groupby('plate_number')[['excess_weight','avg_speed_kmh']].agg({'excess_weight':'sum','avg_speed_kmh':'mean'}).sort_values(by='excess_weight',ascending=False).head(20)

    return merged,top20_weight_offenders

def task5_sensor_drift_check(merged: pd.DataFrame, top20_weight_offenders:pd.DataFrame
) -> tuple[pd.DataFrame,set,set]:

    merged['hour'] = (merged['entry_ts'].dt.day - 1) * 24 + merged['entry_ts'].dt.hour

    merged_2axle = merged[(merged['axle_count'] == 2) & (merged['vehicle_class_declared(axle)'] == 2)]

    lane_median = pd.pivot_table(data=merged_2axle,index='lane_id',columns='hour',values='gross_weight_kg',aggfunc='median')

    hourly_median = lane_median.median(axis=0)

    # finding deviation
    lane_ratio = lane_median.div(hourly_median,axis=1).median(axis=1)
    faultylanes = lane_ratio[(lane_ratio - 1).abs() > 0.04]

    # therefore Lane 1 and Lane 4 sensors give incorrect readings
    # Applying correction factor of 4%
    merged['corrected_reading'] = merged['gross_weight_kg'] / merged["lane_id"].map(faultylanes).fillna(1)


    axle_offenders_corrected = merged[~(merged['axle_count'] == merged['vehicle_class_declared(axle)'])]
    axle_offenders_corrected['excess_weight'] = axle_offenders_corrected['corrected_reading'] - axle_offenders_corrected['legal_limit']
    axle_offenders_corrected.loc[axle_offenders_corrected['excess_weight'] < 0,'excess_weight'] = np.nan

    top20_weight_offenders_corrected = axle_offenders_corrected.groupby('plate_number')[['excess_weight','avg_speed_kmh']].agg({'excess_weight':'sum','avg_speed_kmh':'mean'}).sort_values(by='excess_weight',ascending=False).head(20)

    empty=pd.DataFrame({" | ":[" | "]*20})
    # print(pd.concat((top20_weight_offenders_corrected.reset_index(),empty,top20_weight_offenders.reset_index()),axis=1))

    old_top20 = set(top20_weight_offenders.index)
    new_top20 = set(top20_weight_offenders_corrected.index)

    falsely_accused = old_top20 - new_top20
    newly_caught = new_top20 - old_top20

    print(f"Falsely accused : {falsely_accused}")
    print(f"Newly caught    : {newly_caught}")

    return top20_weight_offenders_corrected,falsely_accused,newly_caught
    # %% [markdown]
    # By correction factor of $\pm4 \% $, the range is $x \geq 0.960 $ and $x \leq 1.040$

#%%
pd.set_option("display.max_rows", 20)
pd.set_option("display.min_rows", 20)
pd.set_option("display.max_columns", 60)
pd.set_option("display.max_colwidth", 60)

# %%
def main() -> None:
    t0 = time.perf_counter()

    loop_df, anpr_df = load_data("data")

    new_loopdf = task1_reconstruct_vehicles(loop_df)

    new_loopdf = task2_detect_straddlers(new_loopdf)

    merged, autocorr_24h = task3_align_camera_clock(new_loopdf, anpr_df)

    merged,raw_top20 = task4_phantom_axle_audit(merged)

    corrected_top20, falsely_accused, newly_caught = task5_sensor_drift_check(merged, raw_top20)

    elapsed = time.perf_counter() - t0
    print(f"\nClock lag 24h correlation: {autocorr_24h:.4f}")
    print(f"Top 20 churn               : {len(falsely_accused)} dropped,{len(newly_caught)} added")
    print(f"Dropped                    : {sorted(falsely_accused)}")
    print(f"Added                      : {sorted(newly_caught)}")
    print()
    print(f"{"Top 20 offenders":^13}")
    print(corrected_top20)
    print(f"\nPipeline finished in {elapsed:.2f}secs.")


if __name__ == "__main__":
    main()
