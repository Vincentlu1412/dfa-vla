import argparse


def main():
    p = argparse.ArgumentParser(description="DFA-VLA auditable LIBERO-Clutter experiment")
    sub = p.add_subparsers(dest="command", required=True)
    q = sub.add_parser("prepare", help="Create and validate paired scenes; no model needed")
    q.add_argument("--config", default="configs/pilot.json")
    q.add_argument("--libero", default="vendor/LIBERO")
    q.add_argument("--out", required=True)
    q = sub.add_parser("run", help="Run a real model; never substitute a dummy policy")
    q.add_argument("--scenes", required=True)
    q.add_argument("--libero", default="vendor/LIBERO")
    q.add_argument("--model", choices=("openvla", "dfa"), required=True)
    q.add_argument("--checkpoint")
    q.add_argument("--revision")
    q.add_argument("--factory")
    q.add_argument("--top-k-override", help="DFA inference only: positive integer or 'all'")
    q.add_argument("--device", default="cuda:0")
    q.add_argument("--attention", choices=("sdpa", "flash_attention_2", "eager"), default="sdpa")
    q.add_argument("--out", required=True)
    q = sub.add_parser("plot", help="Plot only complete paired real-model runs")
    q.add_argument("--openvla", required=True)
    q.add_argument("--dfa", required=True)
    q.add_argument("--out", required=True)
    q = sub.add_parser("compare", help="Use exact same episode and control step in two real runs")
    q.add_argument("--openvla", required=True)
    q.add_argument("--dfa", required=True)
    q.add_argument("--scene-id", required=True)
    q.add_argument("--step", type=int, required=True)
    q.add_argument("--out", required=True)
    q = sub.add_parser("scene-sheet", help="Clutter rendering preview; not a model comparison")
    q.add_argument("--scenes", required=True)
    q.add_argument("--out", required=True)
    args = p.parse_args()
    if args.command == "prepare":
        from .experiment import prepare
        prepare(args.config, args.out, args.libero)
    elif args.command == "run":
        from .experiment import evaluate
        evaluate(args)
    elif args.command == "plot":
        from .report import plot_runs
        plot_runs(args.openvla, args.dfa, args.out)
    elif args.command == "compare":
        from .report import comparison
        comparison(args.openvla, args.dfa, args.scene_id, args.step, args.out)
    elif args.command == "scene-sheet":
        from .report import scene_sheet
        scene_sheet(args.scenes, args.out)


if __name__ == "__main__":
    main()
