"""
Table of the code answers of one or more evaluations, by kind of answer (markdown, to paste in a report).

python -m scripts.evaluate --submission submission/ --families code --save-outputs results/final_code_outputs.jsonl
python -m scripts.code_errors results/final_sft_code_outputs.jsonl results/final_code_outputs.jsonl
python -m scripts.code_errors results/final_code_outputs.jsonl --examples 2    # also print a few failed answers
"""

import argparse
import ast
import json
import os

KINDS = ["correct", "returns a constant", "wrong code", "does not parse", "no code", "over allowance"]


def returns_constant(func):
    """True if the function only returns a literal, e.g. `return 200`."""
    body = [s for s in func.body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))] # no docstring
    if len(body) != 1 or not isinstance(body[0], ast.Return) or body[0].value is None:
        return False
    try:
        ast.literal_eval(body[0].value)
        return True
    except ValueError:
        return False


def kind_of_answer(record, item):
    code = record["extracted"]
    if record["correct"]:
        return "correct"
    if record["over_allowance"]:
        return "over allowance"
    if not code.strip():
        return "no code"
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return "does not parse"
    funcs = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == item["entry_point"]]
    if funcs and returns_constant(funcs[0]):
        return "returns a constant"
    return "wrong code"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("outputs", nargs="*", help="jsonl files written by evaluate --save-outputs")
    parser.add_argument("--outputs", dest="more_outputs", nargs="+", default=[], help=argparse.SUPPRESS) # old form
    parser.add_argument("--suite", type=str, default="data/val/code_val.jsonl")
    parser.add_argument("--subset", type=str, default="mbpp_easy")
    parser.add_argument("--examples", type=int, default=0, help="failed answers printed per kind (last file)")
    args = parser.parse_args()
    args.outputs += args.more_outputs
    assert args.outputs, "give at least one outputs file"

    with open(args.suite, encoding="utf-8") as f:
        items = {item["id"]: item for item in map(json.loads, f)}

    print(f"{args.subset}: number of answers by kind\n")
    print("| outputs | " + " | ".join(KINDS) + " | mean tokens |")
    print("|---" * (len(KINDS) + 2) + "|")
    for path in args.outputs:
        with open(path, encoding="utf-8") as f:
            records = [r for r in map(json.loads, f) if r["subset"] == args.subset]
        kinds = [kind_of_answer(r, items[r["id"]]) for r in records]
        counts = [kinds.count(k) for k in KINDS]
        tokens = sum(r["tokens"] for r in records) / len(records)
        name = os.path.basename(path).replace(".jsonl", "")
        print(f"| {name} | " + " | ".join(f"{c} ({100 * c / len(records):.0f}%)" for c in counts) + f" | {tokens:.0f} |")

    for kind in KINDS[1:]:
        for r, k in [(r, k) for r, k in zip(records, kinds) if k == kind][:args.examples]:
            item = items[r["id"]]
            print("\n" + "=" * 80 + f"\n[{kind}] {r['id']}  (expected function: {item['entry_point']})")
            print("--- question\n" + item["question"].strip())
            print("--- answer\n" + r["output"].strip()[:1200])


if __name__ == "__main__":
    main()
