import csv
idx = list(csv.DictReader(open('data/index/case_index.csv', encoding='utf-8')))
ext = list(csv.DictReader(open('data/extracted/extracted_fields_v2.csv', encoding='utf-8')))
for row in ext[:15]:
    try:
        i = int(row['source_file'].split('_')[0])
    except:
        continue
    gt = idx[i]
    print(f"[{i}] extracted={row['ai_tool']!r:25} | tracker={gt['ai_tool']!r}")
