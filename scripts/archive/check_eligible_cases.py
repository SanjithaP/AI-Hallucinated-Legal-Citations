import csv

NOT_A_TOOL_NAME = {"implied", "unidentified", "unknown", "-", "—", ""}

idx = list(csv.DictReader(open('data/index/case_index.csv', encoding='utf-8')))
ext = list(csv.DictReader(open('data/extracted/extracted_fields_v2.csv', encoding='utf-8')))

for row in ext:
    try:
        i = int(row['source_file'].split('_')[0])
    except (ValueError, IndexError):
        continue
    gt = idx[i]
    gt_tool = (gt.get('ai_tool') or '').strip()
    if gt_tool.lower() not in NOT_A_TOOL_NAME:
        print(f"[{i}] {row['source_file']}")
        print(f"    extracted={row['ai_tool']!r}")
        print(f"    tracker  ={gt_tool!r}")
