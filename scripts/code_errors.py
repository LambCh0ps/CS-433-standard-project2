"""
Sorts the failed code answers of an evaluation by kind of failure, and prints a few of each.

python -m scripts.evaluate --submission submission/ --families code --save-outputs results/final_code_outputs.jsonl
python -m scripts.code_errors --outputs results/final_code_outputs.jsonl --subset mbpp_easy
"""

import argparse
import ast
import json
import re
from collections import Counter


def kind_of_failure(record, item):
    code = record["extracted"]
    if record["over_allowance"]:
        return "over the token allowance"
    if not code.strip():
        return "no code in the answer"
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return "code does not parse"
    names = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    if item["entry_point"] not in names:
        return "wrong or missing function name"
    return "runs, but fails the tests"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs", type=str, required=True, help="jsonl written by evaluate --save-outputs")
    parser.add_argument("--suite", type=str, default="data/val/code_val.jsonl")
    parser.add_argument("--subset", type=str, default="mbpp_easy")
    parser.add_argument("--examples", type=int, default=2, help="examples printed per kind of failure")
    args = parser.parse_args()

    items = {}
    with open(args.suite, encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            items[item["id"]] = item
    with open(args.outputs, encoding="utf-8") as f:
        records = [r for r in map(json.loads, f) if r["subset"] == args.subset]

    failed = [r for r in records if not r["correct"]]
    kinds = {r["id"]: kind_of_failure(r, items[r["id"]]) for r in failed}
    counts = Counter(kinds.values())
    print(f"{args.subset}: {len(records) - len(failed)}/{len(records)} correct, "
          f"mean answer length {sum(r['tokens'] for r in records) / len(records):.0f} tokens")
    for kind, n in counts.most_common():
        print(f"  {kind:<32s} {n:3d}  ({100 * n / len(records):.0f}%)")

    for kind, _ in counts.most_common():
        for r in [r for r in failed if kinds[r["id"]] == kind][:args.examples]:
            item = items[r["id"]]
            print("\n" + "=" * 80 + f"\n[{kind}] {r['id']}  (expected function: {item['entry_point']})")
            print("--- question\n" + item["question"].strip())
            print("--- answer\n" + re.sub(r"\n{3,}", "\n\n", r["output"].strip())[:1200])


if __name__ == "__main__":
    main()
