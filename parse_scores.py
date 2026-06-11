import re

log_file = 'output_summary.log'
lines = []
with open(log_file, 'r', encoding='utf-16') as f:
    in_table = False
    for line in f:
        if 'video_name' in line and 'head_stability_swing' in line:
            in_table = True
            lines.append(line.strip())
        elif in_table:
            if '========' in line:
                break
            if line.strip():
                lines.append(line.strip())

data = []
for line in lines[1:]:
    if 'ACCEPTED' in line:
        parts = line.split('ACCEPTED')
        name = parts[0].strip()
        floats = re.findall(r'-?\d+\.\d+', parts[1])
        if len(floats) >= 3:
            head_stab = float(floats[1])
            data.append({'video': name, 'head_stability': head_stab})
            
data.sort(key=lambda x: x['head_stability'], reverse=True)
print('Top 5 Highest Head Stability Scores:')
for i in range(min(5, len(data))):
    print(f"{i+1}. {data[i]['video']} - {data[i]['head_stability']}")
