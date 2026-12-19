import sys
import json
import time

sys.path.insert(0, 'src')
sys.path.insert(0, 'scripts')

from deep_test_multihop_cliques import mine_cross_work_triangles
from audiobench.chat.providers.ollama_provider import OllamaClient

total, secular = mine_cross_work_triangles(min_weight=0.82)
tri1 = secular[0]
tri2 = secular[1]

test_pairs = [
    {
        'id_a': tri1['a_id'], 'author_a': tri1['a_author'], 'title_a': tri1['a_title'], 'content_a': tri1['a_content'],
        'id_b': tri1['b_id'], 'author_b': tri1['b_author'], 'title_b': tri1['b_title'], 'content_b': tri1['b_content'],
    },
    {
        'id_a': tri2['a_id'], 'author_a': tri2['a_author'], 'title_a': tri2['a_title'], 'content_a': tri2['a_content'],
        'id_b': tri2['c_id'], 'author_b': tri2['c_author'], 'title_b': tri2['c_title'], 'content_b': tri2['c_content'],
    }
]

SYSTEM_PROMPT = """You are AudioBench's Typed Relation Extraction Engine.
Analyze the semantic relationship between two passages retrieved from distinct works.

Classify the relationship into exactly ONE of the following types:
- ELABORATES: One passage explains, illustrates, details, or operationalizes the core concept of the other.
- CONTRADICTS: The passages take directly opposing, conflicting, or mutually exclusive stances.
- INSPIRED_BY: One passage historically, intellectually, or stylistically draws upon the other.
- INDEPENDENT: The passages share common vocabulary or topical domain, but make distinct points without meaningful dependency or opposition.

Edge Direction Rule:
- For ELABORATES and INSPIRED_BY: Set 'from_expression_id' as the elaborating/citing passage, and 'to_expression_id' as the foundational/cited passage.
- For CONTRADICTS and INDEPENDENT: Direction is arbitrary (default from Passage A to Passage B).

Output Format:
You MUST respond with STRICT valid JSON only. No markdown fences, no explanatory preambles.
Schema:
{
  "relation_type": "ELABORATES" | "CONTRADICTS" | "INSPIRED_BY" | "INDEPENDENT",
  "from_expression_id": <int>,
  "to_expression_id": <int>,
  "confidence": <float between 0.0 and 1.0>,
  "rationale": "<1-2 sentences explaining the semantic classification>"
}"""

models = ['gemma4:31b-cloud', 'gpt-oss:120b-cloud']

for m in models:
    print("=" * 60)
    print(f"Testing Model: {m}")
    print("=" * 60)
    client = OllamaClient(model=m)
    for idx, p in enumerate(test_pairs, 1):
        user_prompt = f"""Passage A (ID: {p['id_a']}):
Author: {p['author_a']} — {p['title_a']}
"{p['content_a'].strip()}"

Passage B (ID: {p['id_b']}):
Author: {p['author_b']} — {p['title_b']}
"{p['content_b'].strip()}\""""

        t0 = time.perf_counter()
        resp = client.chat([
            {'role': 'system', 'content': SYSTEM_PROMPT},
            {'role': 'user', 'content': user_prompt}
        ], think=False, temperature=0.1)
        dur = time.perf_counter() - t0
        raw = resp['content'].strip()
        
        # Strip markdown fences if present
        clean_json = raw
        if clean_json.startswith("```"):
            lines = clean_json.splitlines()
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].startswith("```"):
                lines = lines[:-1]
            clean_json = "\n".join(lines).strip()
            
        try:
            parsed = json.loads(clean_json)
            valid_keys = {'relation_type', 'from_expression_id', 'to_expression_id', 'confidence', 'rationale'}
            has_all_keys = valid_keys.issubset(parsed.keys())
            rel = parsed.get('relation_type')
            valid_rel = rel in {'ELABORATES', 'CONTRADICTS', 'INSPIRED_BY', 'INDEPENDENT'}
            print(f"Pair {idx} ({dur:.2f}s): VALID_JSON=True | Keys_OK={has_all_keys} | Rel={rel} (Valid={valid_rel})")
            print(f"  Direction: {parsed.get('from_expression_id')} -> {parsed.get('to_expression_id')}")
            print(f"  Confidence: {parsed.get('confidence')}")
            print(f"  Rationale: {parsed.get('rationale')}")
        except Exception as e:
            print(f"Pair {idx} ({dur:.2f}s): FAILED JSON PARSING: {e}")
            print(f"Raw output:\n{raw}")
        print()
