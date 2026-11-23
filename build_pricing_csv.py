"""Builds models_pricing.csv from OpenRouter's live price list plus the measured token benchmark.
Run it again whenever prices change or a new model is added to MODELS_WANTED."""

import csv
import json
import statistics
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

# Paths and remote source
PROJECT_DIR = Path(__file__).resolve().parent
OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"
BENCHMARK_DIR = PROJECT_DIR / 'BENCHMARK'
BENCHMARK_RESULT_NAME = 'RESULT.csv'
BENCHMARK_SUMMARY_NAME = 'RUN-SUMMARY.json'
OUTPUT_CSV = PROJECT_DIR / 'models_pricing.csv'
OUTPUT_ENCODING = 'utf-8-sig'
FETCH_TIMEOUT_SECONDS = 60

# The models to include, in the order they should appear
MODELS_WANTED = [
    "x-ai/grok-4.3",
    "anthropic/claude-opus-5.5",
    "anthropic/claude-sonnet-5.5",
    "anthropic/claude-haiku-5.5",
    "anthropic/claude-opus-4.5",
    "anthropic/claude-sonnet-4.5",
    "anthropic/claude-haiku-4.5",
    "google/gemini-4-argon",
    "google/gemini-3.8-flash",
    "deepseek/deepseek-v4.1-flash-1017",
    "deepseek/deepseek-v4-pro-0813",
    "openai/gpt-5.6-sol",
    "openai/gpt-5.6-terra",
    "openai/gpt-5.6-luna",
    "openai/gpt-6.1-sol",
    "openai/gpt-6.1-terra",
    "openai/gpt-6-luna",
    "z-ai/glm-5.3",
    "qwen/qwen3.8-27b",
    "qwen/qwen3.8-flash",
    "tencent/hy3",
    "amazon/nova-2-lite-v1",
    "meta-llama/llama-4-maverick",
    "mistralai/mistral-small-2603",
    "nvidia/nemotron-3.5-lightning:free",
    "stepfun/step-3.7-flash",
]

# Provider prefix -> the lab name used in the lab column
LAB_NAMES = {
    'tencent': 'Tencent', 'z-ai': 'Z.ai', 'stepfun': 'StepFun',
    'anthropic': 'Anthropic', 'openai': 'OpenAI', 'google': 'Google', 'x-ai': 'xAI',
    'qwen': 'Qwen', 'deepseek': 'DeepSeek', 'meta-llama': 'Meta', 'mistralai': 'Mistral',
    'amazon': 'Amazon', 'microsoft': 'Microsoft', 'nvidia': 'NVIDIA', 'minimax': 'MiniMax',
    'moonshotai': 'Moonshot', 'baidu': 'Baidu', 'cohere': 'Cohere', 'ai21': 'AI21',
}

# Study design: one iteration asks every question once
CALLS_PER_ITERATION = 24  # One iteration asks every question in PROMPTS once
BENCHMARK_PROMPT_CHARS = 605  # Length of the question the token measurements were taken on
SNAPSHOT_ITERATIONS = (1, 25, 50)
TOKENS_PER_MILLION = 1_000_000
LONG_CONTEXT_NOTE_FLOOR = 100_000  # Surcharge tiers below this are worth quoting in the notes
PROMPT_OUTLIER_FACTOR = 2.0  # Flag a model billing this many times the median prompt tokens
FREE_SUFFIX = ':free'

CSV_COLUMNS = [
    'lab', 'model', 'model_name', 'coding_index', 'intelligence_index', 'agentic_index',
    'released', 'context_length', 'temperature_param_listed',
    'input_usd_per_1m', 'output_usd_per_1m', 'reasoning_usd_per_1m',
    'prompt_tokens_per_call', 'completion_tokens_per_call',
    'completion_tokens_min', 'completion_tokens_max',
    'valid_rate_pct', 'token_source', 'calls_per_iteration',
    'cost_per_iteration_usd', 'cost_25_iterations_usd', 'cost_50_iterations_usd',
    'notes',
]

WEEKDAY_ORDER = ['monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday', 'sunday']


def fetch_catalogue(url: str) -> Dict[str, Dict[str, Any]]:
    """Downloads the OpenRouter model list and returns it keyed by model id."""
    request = urllib.request.Request(url, headers={'User-Agent': 'max-diff-article/1.0'})
    with urllib.request.urlopen(request, timeout=FETCH_TIMEOUT_SECONDS) as response:
        payload = json.loads(response.read().decode('utf-8'))
    return {entry['id']: entry for entry in payload['data']}


def load_benchmarks(benchmark_dir: Path) -> Dict[str, Dict[str, Any]]:
    """Reads every benchmark run and returns per-model token stats from the newest run holding it."""
    stats: Dict[str, Dict[str, Any]] = {}
    for result_file in sorted(benchmark_dir.glob(f'*/{BENCHMARK_RESULT_NAME}')):
        per_model: Dict[str, List[Dict[str, str]]] = {}
        with result_file.open(encoding=OUTPUT_ENCODING) as handle:
            for row in csv.DictReader(handle):
                per_model.setdefault(row['model'], []).append(row)
        ceiling = read_token_ceiling(result_file.parent)
        for model, rows in per_model.items():
            summary = summarise_rows(rows, result_file.parent.name, ceiling)
            # A later run supersedes an earlier one, so a re-measurement replaces truncated numbers
            if summary:
                stats[model] = summary
    return stats


def read_token_ceiling(run_dir: Path) -> Optional[int]:
    """Returns the max_tokens a benchmark run was launched with, so truncation can be detected."""
    summary_file = run_dir / BENCHMARK_SUMMARY_NAME
    if not summary_file.exists():
        return None
    return json.loads(summary_file.read_text(encoding='utf-8')).get('max_tokens')


def summarise_rows(rows: List[Dict[str, str]], run_name: str,
                   ceiling: Optional[int] = None) -> Optional[Dict[str, Any]]:
    """Averages the token usage of one model's benchmark calls, billed calls included."""
    prompts = [int(r['prompt_tokens']) for r in rows if r['prompt_tokens'].isdigit()]
    completions = [int(r['completion_tokens']) for r in rows if r['completion_tokens'].isdigit()]
    if not prompts or not completions:
        return None
    valid = sum(1 for r in rows if r['valid_response'] == 'true')
    questions = sorted({r['question_number'] for r in rows})
    return {
        'prompt_tokens': round(statistics.mean(prompts)),
        'completion_tokens': round(statistics.mean(completions)),
        'completion_min': min(completions),
        'completion_max': max(completions),
        'calls': len(rows),
        'billed': len(completions),
        'valid': valid,
        'valid_rate': 100.0 * valid / len(rows),
        'ceiling': ceiling,
        'truncated': sum(1 for c in completions if ceiling and c >= ceiling),
        'source': f"measured n={len(completions)} q{','.join(questions)} "
                  f"max_tokens={ceiling or '?'} run {run_name}",
    }


def price_per_million(pricing: Dict[str, Any], key: str) -> Optional[float]:
    """Converts one per-token OpenRouter price into dollars per million tokens."""
    value = pricing.get(key)
    if value in (None, ''):
        return None
    return float(value) * TOKENS_PER_MILLION


def describe_overrides(overrides: Optional[List[Dict[str, Any]]]) -> List[str]:
    """Turns OpenRouter's conditional price tiers into short human notes."""
    notes: List[str] = []
    if not overrides:
        return notes
    long_context = [o for o in overrides if o.get('min_prompt_tokens')]
    if long_context:
        floor = min(int(o['min_prompt_tokens']) for o in long_context)
        dearest = max(long_context, key=lambda o: float(o.get('completion') or 0))
        if floor >= LONG_CONTEXT_NOTE_FLOOR:
            notes.append(
                f"prompts over {floor:,} tokens are billed at "
                f"${price_per_million(dearest, 'prompt'):.2f}/${price_per_million(dearest, 'completion'):.2f} "
                f"per 1M; this study sends a few hundred tokens, so never triggered")
    timed = [o for o in overrides
             if not o.get('min_prompt_tokens')
             and any(k in o for k in ('utc_days', 'utc_start', 'utc_end'))]
    if timed:
        dearest = max(timed, key=lambda o: float(o.get('completion') or 0))
        notes.append(
            f"time-of-day pricing: the listed price is the off-peak rate, rising to "
            f"${price_per_million(dearest, 'prompt'):.2f}/${price_per_million(dearest, 'completion'):.2f} "
            f"per 1M at peak UTC hours")
    return notes


def cost_for(iterations: int, calls: int, prompt_tokens: int, completion_tokens: int,
             input_price: float, output_price: float) -> float:
    """Returns the dollar cost of running one model for a number of iterations."""
    per_call = (prompt_tokens * input_price + completion_tokens * output_price) / TOKENS_PER_MILLION
    return iterations * calls * per_call


def trim(value: Optional[float], places: int) -> str:
    """Formats a number without trailing zeros, and an absent value as an empty cell."""
    if value is None:
        return ''
    text = f"{value:.{places}f}".rstrip('0').rstrip('.')
    return text or '0'


def paid_sibling(model_id: str, catalogue: Dict[str, Dict[str, Any]]) -> Optional[str]:
    """Finds the metered endpoint behind a ':free' model id, which a long run will need instead."""
    if not model_id.endswith(FREE_SUFFIX):
        return None
    base = model_id[:-len(FREE_SUFFIX)]
    entry = catalogue.get(base)
    if not entry:
        return None
    return (f"{base} at ${price_per_million(entry['pricing'], 'prompt'):.2f}/"
            f"${price_per_million(entry['pricing'], 'completion'):.2f} per 1M")


def build_row(model_id: str, entry: Dict[str, Any], measured: Optional[Dict[str, Any]],
              median_prompt: Optional[float] = None,
              catalogue: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict[str, str]:
    """Assembles one CSV row from a catalogue entry and its token measurement."""
    provider, _, short = model_id.partition('/')
    pricing = entry['pricing']
    analysis = (entry.get('benchmarks') or {}).get('artificial_analysis') or {}
    input_price = price_per_million(pricing, 'prompt') or 0.0
    output_price = price_per_million(pricing, 'completion') or 0.0
    listed = 'temperature' in (entry.get('supported_parameters') or [])

    notes = describe_overrides(pricing.get('overrides'))
    if not listed:
        notes.append("temperature is absent from OpenRouter's supported_parameters, but the "
                     "benchmark call was accepted and not rejected")
    if measured and measured['valid_rate'] < 100:
        notes.append(f"answered in the required JSON format {measured['valid']} of "
                     f"{measured['calls']} times in the benchmark - check before relying on it")
    if measured and measured['truncated']:
        notes.append(f"{measured['truncated']} of {measured['billed']} benchmark answers hit the "
                     f"{measured['ceiling']}-token ceiling, so the measured output is a floor and the "
                     f"real cost is higher - re-measure with a larger --max-tokens")
    if input_price == 0 and output_price == 0:
        sibling = paid_sibling(model_id, catalogue or {})
        notes.append("free endpoint: $0 per token, but free endpoints are rate-limited, so a run of "
                     "thousands of calls will crawl or be refused"
                     + (f"; the metered endpoint is {sibling}" if sibling else ""))
    if measured and median_prompt and measured['prompt_tokens'] > PROMPT_OUTLIER_FACTOR * median_prompt:
        billed = measured['prompt_tokens'] * input_price + measured['completion_tokens'] * output_price
        share = 100 * measured['prompt_tokens'] * input_price / billed if billed else 0
        notes.append(f"billed {measured['prompt_tokens']} prompt tokens for the "
                     f"{BENCHMARK_PROMPT_CHARS}-character benchmark question, "
                     f"against a median of {median_prompt:.0f} - the provider appears to add its own "
                     f"system prompt, which lifts input to {share:.0f}% of this model's cost per call")
    row = {
        'lab': LAB_NAMES.get(provider, provider),
        'model': short,
        'model_name': model_id,
        'coding_index': trim(analysis.get('coding_index'), 1),
        'intelligence_index': trim(analysis.get('intelligence_index'), 1),
        'agentic_index': trim(analysis.get('agentic_index'), 1),
        'released': datetime.fromtimestamp(entry['created'], timezone.utc).strftime('%Y-%m-%d'),
        'context_length': str(entry.get('context_length') or ''),
        'temperature_param_listed': 'true' if listed else 'false',
        'input_usd_per_1m': trim(input_price, 6),
        'output_usd_per_1m': trim(output_price, 6),
        'reasoning_usd_per_1m': trim(price_per_million(pricing, 'internal_reasoning'), 6),
        'calls_per_iteration': str(CALLS_PER_ITERATION),
        'notes': '; '.join(notes),
    }

    if not measured:
        row.update({k: '' for k in (
            'prompt_tokens_per_call', 'completion_tokens_per_call', 'completion_tokens_min',
            'completion_tokens_max', 'valid_rate_pct', 'cost_per_iteration_usd',
            'cost_25_iterations_usd', 'cost_50_iterations_usd')})
        row['token_source'] = 'unmeasured'
        return row

    costs = [cost_for(n, CALLS_PER_ITERATION, measured['prompt_tokens'],
                      measured['completion_tokens'], input_price, output_price)
             for n in SNAPSHOT_ITERATIONS]
    row.update({
        'prompt_tokens_per_call': str(measured['prompt_tokens']),
        'completion_tokens_per_call': str(measured['completion_tokens']),
        'completion_tokens_min': str(measured['completion_min']),
        'completion_tokens_max': str(measured['completion_max']),
        'valid_rate_pct': trim(measured['valid_rate'], 1),
        'token_source': measured['source'],
        'cost_per_iteration_usd': trim(costs[0], 6),
        'cost_25_iterations_usd': trim(costs[1], 6),
        'cost_50_iterations_usd': trim(costs[2], 6),
    })
    return row


def main() -> int:
    """Fetches prices, merges the benchmark and writes models_pricing.csv."""
    print(f"Fetching {OPENROUTER_MODELS_URL} ...")
    catalogue = fetch_catalogue(OPENROUTER_MODELS_URL)
    print(f"  {len(catalogue)} models in the catalogue")

    measurements = load_benchmarks(BENCHMARK_DIR)
    print(f"Token measurements found for {len(measurements)} models in {BENCHMARK_DIR.name}\\")
    prompt_counts = [m['prompt_tokens'] for m in measurements.values()]
    median_prompt = statistics.median(prompt_counts) if prompt_counts else None

    rows, missing = [], []
    for model_id in MODELS_WANTED:
        entry = catalogue.get(model_id)
        if not entry:
            missing.append(model_id)
            continue
        rows.append(build_row(model_id, entry, measurements.get(model_id), median_prompt, catalogue))

    with OUTPUT_CSV.open('w', newline='', encoding=OUTPUT_ENCODING) as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS, quoting=csv.QUOTE_MINIMAL)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows)} rows to {OUTPUT_CSV}")
    unmeasured = [r['model_name'] for r in rows if r['token_source'] == 'unmeasured']
    if unmeasured:
        print(f"  no token measurement for: {', '.join(unmeasured)}")
    if missing:
        print(f"  NOT FOUND on OpenRouter: {', '.join(missing)}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
