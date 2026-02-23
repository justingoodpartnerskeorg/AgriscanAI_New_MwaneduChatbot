# src/metadata_filter.py
def filter_entries(entries, region=None, crop=None, growth_stage=None):
    filtered = []
    for entry in entries:
        if region and region not in entry.get('region', ''):
            continue
        if crop and crop not in entry.get('crop', ''):
            continue
        if growth_stage and growth_stage not in entry.get('growth_stage', ''):
            continue
        filtered.append(entry)
    return filtered
