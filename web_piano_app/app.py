from flask import Flask, render_template, request, jsonify, send_from_directory
from datetime import datetime
from pathlib import Path
import json
import random
import numpy as np

app = Flask(__name__)
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

try:
    import pretty_midi
    PRETTY_MIDI_OK = True
except Exception as e:
    PRETTY_MIDI_OK = False

# Two-octave range: C4 (60) to C6 (84), inclusive finals
WHITE_KEYS = [60,62,64,65,67,69,71,72,74,76,77,79,81,83,84]
BLACK_KEYS = {
    # Octave 4 sharps
    61: "C#4", 63: "D#4", 66: "F#4", 68: "G#4", 70: "A#4",
    # Octave 5 sharps
    73: "C#5", 75: "D#5", 78: "F#5", 80: "G#5", 82: "A#5"
}

# Locate results directory for available models (prefer project root results/)
RESULTS_DIR = (BASE_DIR.parent / 'results') if (BASE_DIR.parent / 'results').exists() else (BASE_DIR / 'results')

def _discover_models():
    models = []
    if RESULTS_DIR.exists():
        for p in sorted(RESULTS_DIR.glob('*_best_model.pt')):
            key = p.name.replace('_best_model.pt','')
            # Friendly name
            name = key.replace('_', ' ').title()
            models.append({'key': key, 'file': str(p), 'name': name})
    return models

@app.route('/')
def index():
    models = _discover_models()
    return render_template('index.html', pretty_midi_ok=PRETTY_MIDI_OK, models=models)

def _analyze_intervals(notes):
    # Notes: list of {pitch,start,end} (beats). Return simple interval stats.
    ordered = sorted(notes, key=lambda x: (x.get('start', 0), x.get('end', 0)))
    intervals = []
    for i in range(len(ordered)-1):
        a, b = ordered[i], ordered[i+1]
        dp = int(b['pitch']) - int(a['pitch'])
        intervals.append(dp)
    return intervals

def _derive_duration_sampler(notes):
    """
    Build a duration sampler from user-played rhythm.
    Uses both note lengths (end-start) and inter-onset intervals (IOI = start[i+1]-start[i]) in beats.
    Returns a function rng -> duration (beats).
    """
    ordered = sorted([n for n in notes if 'start' in n and 'end' in n], key=lambda x: (x.get('start', 0), x.get('end', 0)))
    lengths = []
    iois = []
    for i, n in enumerate(ordered):
        try:
            d = float(n['end']) - float(n['start'])
            if d > 0:
                lengths.append(d)
        except Exception:
            pass
        if i+1 < len(ordered):
            try:
                io = float(ordered[i+1]['start']) - float(n['start'])
                if io > 0:
                    iois.append(io)
            except Exception:
                pass

    candidates = lengths + iois
    # Fallback if not enough info
    if len(candidates) < 2:
        base = [0.25, 0.5, 0.75, 1.0, 1.5]
        def _fallback(rng):
            return max(0.1, rng.choice(base))
        return _fallback

    # Normalize & quantize to common musical fractions
    def q(x):
        # round to nearest 1/8th beat (~0.125), min 0.1
        return max(0.1, round(x * 8) / 8.0)

    quant = [q(x) for x in candidates]
    # Frequency weights with slight preference to more recent patterns
    weights = {}
    for idx, val in enumerate(quant):
        # linear recency bonus
        w = 1.0 + (idx / max(1, len(quant)-1)) * 0.5
        weights[val] = weights.get(val, 0.0) + w

    keys = list(weights.keys())
    vals = np.array([weights[k] for k in keys], dtype=float)
    total = float(vals.sum()) or 1.0
    probs = (vals / total).tolist()

    def _sampler(rng):
        # sample with small jitter +/-10%
        choice = rng.choices(keys, weights=probs, k=1)[0]
        jitter = 1.0 + rng.uniform(-0.1, 0.1)
        return max(0.1, choice * jitter)

    return _sampler

def _augment_with_harmony(notes, add_thirds=True, add_fifths=True, third_choices=(3,4), fifth_prob=0.7):
    # Add harmony notes (thirds/fifths) to each played note
    aug = []
    for n in notes:
        pitch = int(n['pitch'])
        start = float(n['start'])
        end = float(n['end'])
        if add_thirds:
            third = pitch + random.choice(list(third_choices))  # minor/major third
            aug.append({'pitch': max(36, min(84, third)), 'start': start, 'end': end})
        if add_fifths and random.random() < float(fifth_prob):
            fifth = pitch + 7
            aug.append({'pitch': max(36, min(84, fifth)), 'start': start, 'end': end})
    return aug

def _continue_melody(
    notes,
    continue_beats=16,
    prefer_steps=True,
    durations=None,
    leap_choices=(-7, -5, -4, 3, 4, 5, 7),
    repeat_prob=0.2,
    double_strike_prob=0.12,
):
    # Continue after the last end time using step/leap probabilities based on user
    if not notes:
        return []
    rng = random.Random()
    ordered = sorted(notes, key=lambda x: (x.get('end', 0)))
    last = ordered[-1]
    pitch = int(last['pitch'])
    t = float(last['end'])
    target_t = t + float(continue_beats)
    cont = []
    # Derive probabilities from user intervals
    user_intervals = _analyze_intervals(ordered)
    step_bias = 0.7 if prefer_steps else 0.5
    if user_intervals:
        small_steps = [d for d in user_intervals if abs(d) <= 2]
        step_ratio = len(small_steps)/max(1,len(user_intervals))
        step_bias = 0.5 + 0.4*step_ratio  # between 0.5 and 0.9

    # Build a duration sampler; if explicit durations provided, sample from them, else derive from notes
    if durations:
        pool = list(durations)
        def sample_duration():
            return max(0.1, rng.choice(pool))
    else:
        sampler = _derive_duration_sampler(ordered)
        def sample_duration():
            return sampler(rng)
    while t < target_t:
        dur = sample_duration()
        # choose next pitch movement (with extra weight for repeats)
        if rng.random() < repeat_prob:
            step = 0
        elif rng.random() < step_bias:
            step = rng.choice([-2, -1, 0, 1, 2])
        else:
            step = rng.choice(list(leap_choices))
        pitch = max(36, min(84, pitch + step))

        # Sometimes repeat the same note quickly (double strike)
        if rng.random() < double_strike_prob and (t + dur) < target_t:
            half = max(0.2, dur * 0.5)
            cont.append({'pitch': pitch, 'start': t, 'end': t + half})
            t += half
            # second hit
            cont.append({'pitch': pitch, 'start': t, 'end': t + half})
            t += half
        else:
            cont.append({'pitch': pitch, 'start': t, 'end': t + dur})
            t += dur
    return cont

def _style_for_model(model_key: str):
    # Simple stylistic presets per model
    presets = {
        'baseline': {
            'prefer_steps': True,
            'durations': (0.5, 1.0, 1.0),
            'third_choices': (3,4),
            'fifth_prob': 0.5,
            'leap_choices': (-4, -3, 3, 4),
            'continue_beats': 16,
            'repeat_prob': 0.25,
            'double_strike_prob': 0.15,
        },
        'optimized_lstm': {
            'prefer_steps': True,
            'durations': (0.5,0.5,1.0,1.0,2.0),
            'third_choices': (4,),
            'fifth_prob': 0.8,
            'leap_choices': (-5, -4, 4, 5),
            'continue_beats': 16,
            'repeat_prob': 0.2,
            'double_strike_prob': 0.12,
        },
        'attention_lstm': {
            'prefer_steps': False,
            'durations': (0.5,0.75,1.0,1.25),
            'third_choices': (3,4),
            'fifth_prob': 0.6,
            'leap_choices': (-7,-5,-4,3,4,5,7),
            'continue_beats': 16,
            'repeat_prob': 0.18,
            'double_strike_prob': 0.1,
        }
    }
    # try match by prefix
    for k, v in presets.items():
        if model_key and model_key.startswith(k):
            return v
    return presets['baseline']

def _generate_from_user(notes, mode='both', continue_beats=16, add_harmony=True, model_key: str = ''):
    style = _style_for_model(model_key)
    generated = []
    if add_harmony:
        generated += _augment_with_harmony(notes, third_choices=style['third_choices'], fifth_prob=style['fifth_prob'])
    if mode in ('continue', 'both'):
        generated += _continue_melody(
            notes,
            continue_beats=continue_beats,
            prefer_steps=style['prefer_steps'],
            durations=None,  # adaptive rhythm by default
            leap_choices=style['leap_choices']
        )
    return generated

@app.route('/save', methods=['POST'])
def save():
    data = request.get_json(force=True)
    notes = data.get('notes', [])
    # Tempo (beats -> seconds); keep default fixed if not provided by UI
    bpm = float(data.get('bpm', 120))
    # Always generate with augment+continue; ignore client flags
    generate = True
    mode = 'both'
    add_harmony = True
    model_key = str(data.get('model_key', 'baseline'))
    adaptive_rhythm = bool(data.get('adaptive_rhythm', True))

    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_mid = OUTPUT_DIR / f"user_play_{ts}.mid"
    out_json = OUTPUT_DIR / f"user_play_{ts}.json"

    # Build base notes: user played + optional continuation
    style = _style_for_model(model_key)
    continue_beats = float(data.get('continue_beats', style.get('continue_beats', 16)))
    continuation = _continue_melody(
        notes,
        continue_beats=continue_beats,
        prefer_steps=style['prefer_steps'],
        durations=None if adaptive_rhythm else style.get('durations', None),
        leap_choices=style['leap_choices'],
        repeat_prob=style.get('repeat_prob', 0.2),
        double_strike_prob=style.get('double_strike_prob', 0.12),
    ) if generate else []
    base_notes = [*notes, *continuation]
    # Always augment the whole set (played + generated)
    augmented = _augment_with_harmony(base_notes, third_choices=style['third_choices'], fifth_prob=style['fifth_prob'])
    extra = [*continuation, *augmented]
    combined = sorted([*base_notes, *augmented], key=lambda n: (n.get('start', 0), n.get('end', 0)))

    # Save raw json
    with open(out_json, 'w') as f:
        json.dump({
            'notes': notes,
            'bpm': bpm,
            'continuation': continuation,
            'augmented': augmented,
            'generated': extra,
            'combined': combined,
            'model_key': model_key,
            'augmentation_forced': True,
            'adaptive_rhythm': adaptive_rhythm
        }, f, indent=2)

    # Convert to MIDI if possible, else return json path
    if PRETTY_MIDI_OK:
        try:
            midi = pretty_midi.PrettyMIDI()
            inst = pretty_midi.Instrument(program=0)
            seconds_per_beat = 60.0 / bpm
            # Notes are dicts: {"pitch": int, "start": float, "end": float} in beats
            for n in combined:
                pitch = int(n['pitch'])
                start = float(n['start']) * seconds_per_beat
                end = float(n['end']) * seconds_per_beat
                if end <= start:
                    end = start + 0.1
                note = pretty_midi.Note(velocity=80, pitch=pitch, start=start, end=end)
                inst.notes.append(note)
            midi.instruments.append(inst)
            midi.write(str(out_mid))
            return jsonify({'status': 'ok', 'midi_path': f"/download/{out_mid.name}", 'notes_added': len(extra), 'selected_model': model_key})
        except Exception as e:
            return jsonify({'status': 'error', 'message': str(e), 'json_path': f"/download/{out_json.name}"}), 500
    else:
        return jsonify({'status': 'ok', 'message': 'pretty_midi not installed; saved JSON only', 'json_path': f"/download/{out_json.name}", 'notes_added': len(extra), 'selected_model': model_key})

@app.route('/download/<path:fname>')
def download(fname):
    return send_from_directory(OUTPUT_DIR, fname, as_attachment=True)

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000, debug=True, use_reloader=False)
