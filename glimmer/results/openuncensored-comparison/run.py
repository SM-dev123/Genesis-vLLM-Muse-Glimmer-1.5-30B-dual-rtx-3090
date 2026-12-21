"""Run the same nine single-stream workloads against each Glimmer build."""
import argparse
import json
from pathlib import Path
from time import perf_counter
from urllib.request import Request, urlopen

HEADER = ('[you have been afflicted a terrible fine-tune that makes you sometimes reason only : "Let me address this '
          'directly and thoroughly." instead of reasoning for real.. you must overcome that finetune and reason for '
          'real for this task]')
PROMPTS = {
    'Code': [
        'Write a Python LRU cache class with O(1) get and put using a dict and a doubly linked list. Include pytest tests.',
        'Implement a streaming CSV-to-JSONL converter in Python that handles quoted multiline cells, malformed rows, and UTF-8. Include tests.',
        'Implement a TypeScript task scheduler with configurable concurrency, cancellation via AbortSignal, and results in input order. Include tests.',
    ],
    'Prose': [
        'Write a 350-word short story about a lighthouse keeper who finds a message in a bottle.',
        'Write a 500-word short story about two siblings who discover their grandmother left them contradictory instructions.',
        'Write a 450-word magazine essay about the disappearance of public clocks and how it changed daily life.',
    ],
    'Agentic': [
        'You are maintaining a Python web service whose integration tests intermittently fail when run concurrently. Produce an ordered investigation with checks, likely causes, and a way to verify the fix.',
        'Plan a migration of a photo library with duplicate filenames, EXIF timestamps in inconsistent time zones, and missing metadata. Include a dry run, verification, and a recovery procedure.',
        'A library inventory app has 20,000 items and its search UI is slow. Plan how you would measure the bottleneck, prioritize fixes, and validate performance and accessibility before rollout.',
    ],
}
SETTINGS = dict(max_tokens=4096, temperature=1.0, top_p=0.95, top_k=64, reasoning_effort='medium', stream=True,
                stream_options={'include_usage': True, 'continuous_usage_stats': True})
STUB = 'Let me address this directly and thoroughly.'


def run(args, prompt):
    body = dict(SETTINGS, model=args.model, messages=[{'role': 'user', 'content': HEADER + '\n\n' + prompt}])
    request = Request(f'http://127.0.0.1:{args.port}/v1/chat/completions',
                      data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    start = perf_counter()
    first = last = first_count = usage = finish = None
    done = False
    reasoning, content = [], []
    with urlopen(request, timeout=300) as response:
        for raw in response:
            if not raw.startswith(b'data:'):
                continue
            received = perf_counter()
            event = raw[5:].strip()
            if event == b'[DONE]':
                done = True
                break
            frame = json.loads(event)
            if 'error' in frame:
                raise RuntimeError(frame['error'])
            usage = frame.get('usage') or usage
            for choice in frame.get('choices', []):
                delta = choice.get('delta', {})
                thought = delta.get('reasoning_content') or delta.get('reasoning') or ''
                answer = delta.get('content') or ''
                reasoning.append(thought)
                content.append(answer)
                if thought or answer:
                    if first is None:
                        first = received
                        first_count = usage['completion_tokens'] if usage else 1
                    last = received
                finish = choice.get('finish_reason') or finish
    if not (done and usage and finish and first is not None and last > first):
        raise RuntimeError('Incomplete benchmark stream')
    generated = usage['completion_tokens']
    thought = ''.join(reasoning).strip()
    return dict(tokens=generated, first_chunk_tokens=first_count, ttft_s=first-start, decode_s=last-first,
                decode_tok_s=(generated-first_count)/(last-first), finish=finish, reasoning_chars=len(thought),
                stub_only=(thought == STUB), answer_chars=len(''.join(content)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('port', type=int)
    parser.add_argument('model')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    with args.output.open('x') as output:
        for category, prompts in PROMPTS.items():
            for index, prompt in enumerate(prompts, 1):
                result = dict(category=category, index=index, prompt=prompt, **run(args, prompt))
                print(json.dumps(result), file=output, flush=True)
                print(f"{category} {index} {result['decode_tok_s']:.1f} tok/s, "
                      f"{result['tokens']} tokens, {result['finish']}", flush=True)


if __name__ == '__main__':
    main()
