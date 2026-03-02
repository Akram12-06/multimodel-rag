from __future__ import annotations

import argparse
import json


def main() -> None:
    parser = argparse.ArgumentParser(description="Query the multimodal RAG.")
    parser.add_argument("query", type=str, nargs="?", help="Question to ask")
    parser.add_argument("--top-k-each", type=int, default=3)
    parser.add_argument("--show-retrieved", action="store_true")
    args = parser.parse_args()

    from .rag import MultiModalRAG

    rag = MultiModalRAG()

    if args.query:
        result = rag.answer(args.query, top_k_each=args.top_k_each)
        print("\n=== Answer ===\n")
        print(result["answer"])
        if args.show_retrieved:
            print("\n=== Retrieved ===\n")
            print(json.dumps(result["retrieved"], indent=2)[:8000])
        return

    print("Interactive multimodal RAG. Type 'exit' to quit.")
    while True:
        q = input("\n> ").strip()
        if q.lower() in {"exit", "quit"}:
            break
        if not q:
            continue

        result = rag.answer(q, top_k_each=args.top_k_each)
        print("\n=== Answer ===\n")
        print(result["answer"])


if __name__ == "__main__":
    main()
