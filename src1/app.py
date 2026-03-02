from __future__ import annotations

import argparse
import json


def main() -> None:
    parser = argparse.ArgumentParser(description="Package-only embedding/retrieval experiment.")
    parser.add_argument("query", type=str, nargs="?", help="Query text")
    parser.add_argument("--top-k-each", type=int, default=3)
    parser.add_argument("--build", action="store_true", help="Build experiment vector store if empty.")
    parser.add_argument("--rebuild", action="store_true", help="Recreate experiment collections and rebuild.")
    parser.add_argument("--max-text", type=int, default=-1, help="-1 means full wikipedia_embeddings.json")
    parser.add_argument("--max-image", type=int, default=1500)
    parser.add_argument("--max-audio", type=int, default=1)
    parser.add_argument("--skip-audio", action="store_true", help="Disable audio model/indexing for this run.")
    parser.add_argument("--show-retrieved", action="store_true")
    args = parser.parse_args()

    from .rag import PackageOnlyExperiment

    exp = PackageOnlyExperiment(enable_audio=not args.skip_audio)
    max_text = None if args.max_text < 0 else args.max_text

    if args.build or args.rebuild:
        counts = exp.build_index(
            max_text=max_text,
            max_image=args.max_image,
            max_audio=args.max_audio,
            rebuild=args.rebuild,
        )
        print("\n=== Index Build ===\n")
        print(json.dumps(counts, indent=2))

    if args.query:
        results = exp.retrieve(args.query, top_k_each=args.top_k_each)
        print("\n=== Retrieval ===\n")
        print(f"query={args.query}")
        if args.show_retrieved:
            payload = [
                {
                    "modality": x.modality,
                    "id": x.id,
                    "score": x.score,
                    "document": x.document,
                    "url": x.url,
                    "file_path": x.file_path,
                }
                for x in results
            ]
            print(json.dumps(payload, indent=2)[:12000])
        else:
            for x in results:
                ref = x.url if x.modality == "text" else x.file_path
                print(f"{x.modality:5s} score={x.score:.4f} id={x.id} ref={ref}")
        return

    print("Interactive retrieval shell (src1). Type 'exit' to quit.")
    while True:
        q = input("\n> ").strip()
        if q.lower() in {"exit", "quit"}:
            break
        if not q:
            continue
        results = exp.retrieve(q, top_k_each=args.top_k_each)
        for x in results:
            ref = x.url if x.modality == "text" else x.file_path
            print(f"{x.modality:5s} score={x.score:.4f} id={x.id} ref={ref}")


if __name__ == "__main__":
    main()
