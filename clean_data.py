import pandas as pd
import numpy as np

df = pd.read_csv('bangkok_combined.csv')

# Delete ID columns
del df['ticket_id']
del df['star']

# Change date to proper datetime format
df['timestamp'] = pd.to_datetime(df['timestamp'].str.split(".").str[0])
df['timestamp_inprogress'] = pd.to_datetime(df['timestamp_inprogress'].str.split(".").str[0])
df['timestamp_finished'] = pd.to_datetime(df['timestamp_finished'].str.split(".").str[0])
df['last_activity'] = pd.to_datetime(df['last_activity'].str.split(".").str[0])

# Filter for only bangkok issues
df = df[df["province"] == "กรุงเทพมหานคร"]
del df['province']

# Map state name for easier data manipulation
thai_to_english_state = {
    'รอรับเรื่อง': 'waiting',
    'กำลังดำเนินการ': 'in_progress',
    'เสร็จสิ้น': 'finished',
}
df['state'] = df['state'].apply(lambda x: thai_to_english_state.get(x, x))

# Only select issues that are completed without any re-opens
df = df[df['count_reopen'] == 0]
df = df[df['state'] == 'finished']
del df['count_reopen']
del df['state']


# Drop all issues that isn't assigned a type
df.dropna(subset=['type'], inplace=True)

# Clean the type feature
remap_others = {
    'เรื่องร้องทุกข์ประเภทอื่น ๆ - เรื่องร้องเรียนที่ไม่สามารถจัดเข้าประเภทใด': 'อื่นๆ',
}
df['cleaned_type'] = df['type'].apply(lambda x: x.split(" -> ")[-1])
df['cleaned_type'] = df['cleaned_type'].apply(lambda x: remap_others.get(x, x))

# Drop all issues that doesn't have finished duration
df.dropna(subset=['duration_minutes_finished'], inplace=True)

# Add additional feature
df['log_duration_minutes_total'] = np.log1p(df['duration_minutes_total'])
df['duration_hours_total'] = df['duration_minutes_total'] / 60
df['duration_days_total'] = df['duration_hours_total'] / 24
df['rough_location'] = df['subdistrict'].fillna('unknown') + ', ' + df['district'].fillna('unknown')

# Save df
df.to_csv('bangkok_combined_cleaned_with_ticket_id.csv', index=False)
