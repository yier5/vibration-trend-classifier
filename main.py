import os
import sys
import json
import math

def process_file(in_path, out_path):
    try:
        with open(in_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except Exception:
        return

    timestamps = data.get('timestamps', [])
    values = data.get('values', [])
    n = len(timestamps)
    if n == 0 or len(values) != n:
        with open(out_path, 'w', encoding='utf-8') as f:
            f.write(json.dumps({"label": "insufficient_data", "onset_time": None}) + '\n')
        return

    # Sort by timestamp
    paired = sorted(zip(timestamps, values))
    ts = [p[0] for p in paired]
    vals = [p[1] for p in paired]

    # Largest-ratio-gap split for floor detection
    sorted_vals = sorted(vals)
    floor_thresh = -1.0
    best_ratio = 1.0
    best_j = -1
    max_j = n // 2
    for j in range(1, max_j + 1):
        v_low = sorted_vals[j-1]
        v_high = sorted_vals[j]
        if v_low > 1e-9:
            ratio = v_high / v_low
            if ratio > best_ratio:
                best_ratio = ratio
                best_j = j
    if best_ratio > 2.0 and best_j != -1:
        floor_thresh = math.sqrt(sorted_vals[best_j-1] * sorted_vals[best_j])

    active_indices = []
    for i, v in enumerate(vals):
        if floor_thresh > 0 and v <= floor_thresh:
            continue
        active_indices.append(i)

    num_active = len(active_indices)
    
    # Rule A: Fewer than 15 active readings
    if num_active < 15:
        out_data = {"label": "insufficient_data", "onset_time": None}
        with open(out_path, 'w', encoding='utf-8') as f:
            f.write(json.dumps(out_data) + '\n')
        return

    active_ts = [ts[i] for i in active_indices]
    active_vals = [vals[i] for i in active_indices]

    # Rule B: Last active minus first active time < 14 days
    span = active_ts[-1] - active_ts[0]
    if span < 14.0:
        out_data = {"label": "insufficient_data", "onset_time": None}
        with open(out_path, 'w', encoding='utf-8') as f:
            f.write(json.dumps(out_data) + '\n')
        return

    # Establish baseline from early active readings (e.g. first 15% or first 10 days)
    early_cutoff = active_ts[0] + min(15.0, span * 0.2)
    early_vals = [v for t, v in zip(active_ts, active_vals) if t <= early_cutoff]
    if len(early_vals) < 5:
        early_vals = active_vals[:max(5, len(active_vals) // 4)]

    early_vals_sorted = sorted(early_vals)
    base_med = early_vals_sorted[len(early_vals_sorted) // 2]
    mad = sorted([abs(v - base_med) for v in early_vals])
    base_mad = mad[len(mad) // 2] if mad else 1.0
    if base_mad < 1e-5:
        base_mad = 0.05 * (abs(base_med) + 1.0)

    # Detect departures using two-detector design (S and W)
    smooth = []
    for i in range(len(active_vals)):
        window = sorted(active_vals[max(0, i-1):min(len(active_vals), i+2)])
        smooth.append(window[len(window)//2])

    high_thresh = base_med + max(3.0 * base_mad, 0.2 * abs(base_med))

    onset_idx = -1
    for i in range(len(active_ts) - 3):
        # Detector S: 3 consecutive smooth points > high_thresh with persistence check
        trig_s = False
        if smooth[i] > high_thresh and smooth[i+1] > high_thresh and smooth[i+2] > high_thresh:
            sub_s = sorted(smooth[i:min(len(smooth), i+8)])
            med_s = sub_s[len(sub_s)//2]
            if med_s > high_thresh:
                trig_s = True

        # Detector W: window-median shift
        trig_w = False
        if 8 <= i <= len(active_vals) - 8:
            pre_w = sorted(active_vals[i-8:i])
            med_pre = pre_w[len(pre_w)//2]
            post_w = sorted(active_vals[i:i+8])
            med_post = post_w[len(post_w)//2]
            if med_post > med_pre + max(2.0 * base_mad, 0.10 * abs(med_pre)):
                trig_w = True

        if trig_s or trig_w:
            # Check confirmation requirements:
            # at least 6 active readings strictly before onset spanning >= 10 days
            # at least 7 active readings at/after onset spanning >= 14 days
            pre_count = i
            post_count = len(active_ts) - i
            if pre_count >= 6 and post_count >= 7:
                pre_span = active_ts[i-1] - active_ts[0] # roughly strictly before or up to onset-1
                post_span = active_ts[-1] - active_ts[i]
                if pre_span >= 10.0 and post_span >= 14.0:
                    onset_idx = i
                    break
                else:
                    # Check Rule C shape condition if post span < 14
                    if 2 <= post_count <= 5 and post_span < 7.0:
                        out_data = {"label": "insufficient_data", "onset_time": None}
                        with open(out_path, 'w', encoding='utf-8') as f:
                            f.write(json.dumps(out_data) + '\n')
                        return
            else:
                if 2 <= post_count <= 5 and (active_ts[-1] - active_ts[i]) < 7.0:
                    out_data = {"label": "insufficient_data", "onset_time": None}
                    with open(out_path, 'w', encoding='utf-8') as f:
                        f.write(json.dumps(out_data) + '\n')
                    return

    if onset_idx == -1:
        # Check for sustained rise without sharp step
        # Evaluate trend slope across active series
        n_a = len(active_ts)
        mean_t = sum(active_ts) / n_a
        mean_v = sum(active_vals) / n_a
        num = sum((active_ts[j] - mean_t) * (active_vals[j] - mean_v) for j in range(n_a))
        den = sum((active_ts[j] - mean_t)**2 for j in range(n_a))
        slope = num / den if den > 0 else 0.0
        
        start_avg = sum(active_vals[:10]) / min(10, n_a)
        end_avg = sum(active_vals[-10:]) / min(10, n_a)
        
        if slope > 0.08 and end_avg > start_avg + 3.0 * base_mad:
            label = "sustained_rise"
            # Find when sustained rise started crossing base_med + 2*base_mad
            onset_time = active_ts[0]
            for j, v in zip(active_ts, active_vals):
                if v > base_med + 2.0 * base_mad:
                    onset_time = j
                    break
        else:
            label = "no_change"
            onset_time = None
    else:
        onset_time = active_ts[onset_idx]
        post_vals = active_vals[onset_idx:]
        post_ts = active_ts[onset_idx:]
        
        # Classify shape: step_stable, sustained_rise, or spike_recovery
        mid_val = sum(post_vals[:len(post_vals)//2]) / max(1, len(post_vals)//2)
        end_val = sum(post_vals[-5:]) / min(5, len(post_vals))
        max_post = max(post_vals)
        
        step = mid_val - base_med

        # Rule C check / insufficient data check or classification distinction
        # Check if spike_recovery: peaks and then recovers toward baseline
        if max_post > base_med + 4.0 * base_mad and end_val < base_med + 0.5 * (max_post - base_med):
            label = "spike_recovery"
        elif end_val > mid_val + max(2.0 * base_mad, 0.35 * abs(step)) and end_val > base_med + 5.0 * base_mad:
            label = "sustained_rise"
        else:
            label = "step_stable"

    if label == "no_change" or label == "insufficient_data":
        onset_time = None
    elif onset_time is not None:
        onset_time = float(onset_time)

    out_data = {"label": label, "onset_time": onset_time}
    with open(out_path, 'w', encoding='utf-8') as f:
        f.write(json.dumps(out_data) + '\n')

def main():
    input_dir = os.environ.get('MAKEFUN_INPUT_DIR', '/input')
    output_dir = os.environ.get('MAKEFUN_OUTPUT_DIR', '/output')
    os.makedirs(output_dir, exist_ok=True)
    if os.path.exists(input_dir):
        for name in os.listdir(input_dir):
            if name.endswith('.in'):
                in_p = os.path.join(input_dir, name)
                out_p = os.path.join(output_dir, name[:-3] + '.out')
                process_file(in_p, out_p)

if __name__ == '__main__':
    main()
