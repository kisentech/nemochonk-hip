#!/usr/bin/env python3
"""Verify 0/N greedy determinism against a running nemochonk-hip OpenAI server."""

import argparse
import json
import sys
import urllib.request


def query(base_url: str, api_key: str, prompt: str, max_tokens: int, effort: str) -> dict:
    payload = {
        "model": "NemoChonk-Nano-95B-A7B-Preview",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "reasoning_effort": effort,
    }
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--api-key-file", default="api.key")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--effort", default="low")
    args = ap.parse_args()

    api_key = ""
    try:
        with open(args.api_key_file) as f:
            api_key = f.read().strip()
    except OSError:
        pass

    prompts = [
        "Write a Python function to compute the nth Fibonacci number and explain its time complexity in one sentence.",
        "日本の首都はどこですか？簡潔に答えてください。",
    ]

    mismatches = 0
    for idx, p in enumerate(prompts):
        r1 = query(args.url, api_key, p, args.max_tokens, args.effort)
        r2 = query(args.url, api_key, p, args.max_tokens, args.effort)
        m1 = r1["choices"][0]["message"]
        m2 = r2["choices"][0]["message"]
        ok = (m1 == m2)
        print(f"[prompt {idx}] match={ok} | reasoning_len={len(m1.get('reasoning') or '')} content_len={len(m1.get('content') or '')}")
        if not ok:
            mismatches += 1

    print(f"Greedy agreement: {len(prompts) - mismatches}/{len(prompts)} exact matches")
    sys.exit(0 if mismatches == 0 else 1)


if __name__ == "__main__":
    main()
