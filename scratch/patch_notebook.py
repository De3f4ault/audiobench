import json
import ast

with open('notebooks/transcriptions.ipynb') as f:
    nb = json.load(f)

# Update Cell 8 code
cell8 = nb['cells'][8]
src = cell8['source']
if isinstance(src, list):
    src = ''.join(src)

# Calibrated aggregate_to_paragraphs with min_duration=26.0, max_duration=38.0 and duration-weighted logprob
old_func_start = 'def aggregate_to_paragraphs(segments, min_duration=20.0, max_duration=35.0, pause_threshold=0.8):'
assert old_func_start in src, 'old aggregate_to_paragraphs header not found'

calibrated_func = '''def aggregate_to_paragraphs(segments, min_duration=26.0, max_duration=38.0, pause_threshold=0.8):
    """Aggregate raw micro-segments into cohesive ~28–32s paragraphs.

    Preserves 100% of word timestamps in each segment's words array while grouping
    speech into narrative units that match Audiobench production standards
    (David Goggins / Cameron Hanes ~30s paragraph structure).

    A paragraph split is triggered when:
      1. Accumulated duration >= min_duration AND text ends with sentence-ending punctuation (. ! ? " ” '), OR
      2. Accumulated duration >= min_duration AND an acoustic pause >= pause_threshold is detected, OR
      3. Accumulated duration >= max_duration (hard ceiling preventing run-on blocks).
    """
    if not segments:
        return []

    paragraphs = []
    curr_words = []
    curr_texts = []
    curr_start = None
    curr_end = None
    curr_chap = None
    curr_durs = []
    curr_avg_logprob = []
    curr_no_speech = []

    for s in segments:
        s_start = s['start']
        s_end = s['end']
        s_text = s['text'].strip()
        s_words = s.get('words', [])
        s_chap = s.get('chapter_id')
        dur_s = s_end - s_start
        avg_lp = s.get('avg_logprob', -0.5)
        ns_prob = s.get('no_speech_prob', 0.0)

        if not s_text:
            continue

        if curr_start is None:
            curr_start = s_start
            curr_end = s_end
            curr_chap = s_chap
            curr_texts = [s_text]
            curr_words = list(s_words)
            curr_durs = [dur_s]
            curr_avg_logprob = [avg_lp]
            curr_no_speech = [ns_prob]
            continue

        dur = s_end - curr_start
        pause = s_start - curr_end
        last_text = curr_texts[-1] if curr_texts else ''
        ends_sentence = last_text[-1:] in ('.', '!', '?', '\"', '”', \"'\")

        should_split = (
            (s_chap != curr_chap) or
            (dur >= min_duration and ends_sentence) or
            (dur >= min_duration and pause >= pause_threshold) or
            (dur >= max_duration)
        )

        if should_split:
            full_text = ' '.join(curr_texts).strip()
            tot_d = curr_end - curr_start
            if tot_d > 0 and curr_durs:
                weighted_lp = sum(d * lp for d, lp in zip(curr_durs, curr_avg_logprob)) / tot_d
                weighted_ns = sum(d * ns for d, ns in zip(curr_durs, curr_no_speech)) / tot_d
            else:
                weighted_lp = sum(curr_avg_logprob) / len(curr_avg_logprob) if curr_avg_logprob else -0.5
                weighted_ns = sum(curr_no_speech) / len(curr_no_speech) if curr_no_speech else 0.0

            paragraphs.append({
                "text":           full_text,
                "start":          round(curr_start, 3),
                "end":            round(curr_end, 3),
                "speaker":        None,
                "avg_logprob":    round(weighted_lp, 4),
                "no_speech_prob": round(weighted_ns, 4),
                "chapter_id":     curr_chap,
                "duration":       round(tot_d, 3),
                "word_count":     len(full_text.split()),
                "words":          curr_words,
            })
            curr_start = s_start
            curr_end = s_end
            curr_chap = s_chap
            curr_texts = [s_text]
            curr_words = list(s_words)
            curr_durs = [dur_s]
            curr_avg_logprob = [avg_lp]
            curr_no_speech = [ns_prob]
        else:
            curr_texts.append(s_text)
            curr_words.extend(s_words)
            curr_end = s_end
            curr_durs.append(dur_s)
            curr_avg_logprob.append(avg_lp)
            curr_no_speech.append(ns_prob)

    if curr_texts:
        full_text = ' '.join(curr_texts).strip()
        tot_d = curr_end - curr_start
        if tot_d > 0 and curr_durs:
            weighted_lp = sum(d * lp for d, lp in zip(curr_durs, curr_avg_logprob)) / tot_d
            weighted_ns = sum(d * ns for d, ns in zip(curr_durs, curr_no_speech)) / tot_d
        else:
            weighted_lp = sum(curr_avg_logprob) / len(curr_avg_logprob) if curr_avg_logprob else -0.5
            weighted_ns = sum(curr_no_speech) / len(curr_no_speech) if curr_no_speech else 0.0

        paragraphs.append({
            "text":           full_text,
            "start":          round(curr_start, 3),
            "end":            round(curr_end, 3),
            "speaker":        None,
            "avg_logprob":    round(weighted_lp, 4),
            "no_speech_prob": round(weighted_ns, 4),
            "chapter_id":     curr_chap,
            "duration":       round(tot_d, 3),
            "word_count":     len(full_text.split()),
            "words":          curr_words,
        })

    return paragraphs'''

# Find end of old aggregate_to_paragraphs
end_marker = 'return paragraphs\n\n# 8. Main entry point'
assert end_marker in src, 'end_marker not found'

start_idx = src.index(old_func_start)
end_idx = src.index(end_marker) + len('return paragraphs')

src = src[:start_idx] + calibrated_func + src[end_idx:]

tree = ast.parse(src)
print('AST parse successful, top-level statements:', len(tree.body))

cell8['source'] = src

with open('notebooks/transcriptions.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print('notebooks/transcriptions.ipynb calibrated and verified!')
