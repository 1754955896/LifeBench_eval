"""
CLI entry point for LifeBench_eval.

Usage:
    python cli.py --dataset lifebench --system lifemem
    python cli.py --dataset lifebench --system lifemem --smoke
    python cli.py --dataset lifebench --system lifemem --stages search answer evaluate
"""
import argparse
import asyncio
import os
import sys
import io
from pathlib import Path

# Fix for Windows ASCII encoding issue with Chinese characters
if sys.platform == 'win32':
    try:
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
    except Exception:
        pass

# Disable asyncio debug mode before any asyncio operations
os.environ["PYTHONASYNCIODEBUG"] = "0"

from dotenv import load_dotenv

project_root = Path(__file__).parent.resolve()
src_path = project_root / "src"
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

# Load LifeBench_eval/.env for LLM_API_KEY, VECTORIZE_API_KEY, etc.
load_dotenv(project_root / ".env")

from src.adapters.registry import create_adapter
from src.builders.registry import create_builder
from src.evaluators.registry import create_evaluator
from src.loaders.registry import load_dataset
from src.pipeline import Pipeline
from src.trackers import PerOpTracker, GlobalMonitor
from src.trackers.system_trackers import get_tracker
from src.utils.config import load_yaml, normalize_system_config


def deep_merge_config(base: dict, override: dict) -> dict:
    """Deep merge configuration dictionaries."""
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = deep_merge_config(result[key], value)
        else:
            result[key] = value
    return result


async def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="LifeBench Memory System Evaluation Framework")

    parser.add_argument(
        "--dataset", type=str, required=True, help="Dataset name (e.g., lifebench)"
    )
    parser.add_argument(
        "--system", type=str, required=True, help="System name (e.g., lifemem)"
    )
    parser.add_argument(
        "--stages",
        nargs="+",
        default=None,
        help="Stages to run (add, search, answer, evaluate). Default: all",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Enable smoke test mode",
    )
    parser.add_argument(
        "--smoke-messages",
        type=int,
        default=10,
        help="Smoke test: number of messages (default: 10)",
    )
    parser.add_argument(
        "--smoke-questions",
        type=int,
        default=3,
        help="Smoke test: number of questions (default: 3)",
    )
    parser.add_argument(
        "--from-conv",
        type=int,
        default=0,
        help="Starting conversation index (inclusive, 0-based). Default: 0",
    )
    parser.add_argument(
        "--to-conv",
        type=int,
        default=None,
        help="Ending conversation index (exclusive). Default: all",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Run name for distinguishing multiple runs",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory. Default: results/{dataset}-{system}[-{run_name}]",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug mode (detailed ingestion logs)",
    )
    parser.add_argument(
        "--tracker-interval",
        type=float,
        default=5.0,
        help="GlobalMonitor sampling interval in seconds (default: 5.0)",
    )
    parser.add_argument(
        "--enable-tracker",
        action="store_true",
        help="Enable resource tracking for the memory system",
    )
    parser.add_argument(
        "--serial",
        action="store_true",
        help="Force serial execution, overriding all runner concurrency settings",
    )

    parser.add_argument("--trace-sources", action="store_true",
                        help="LifeBench retrieval only: trace memory units and compute source Recall@K")
    parser.add_argument("--density-condition", choices=["near", "far", "core", "full"],
                        help="Use the density pilot manifest (implies --trace-sources)")
    parser.add_argument("--density-users", nargs="+",
                        help="Pilot IDs (default: sunyuwei yuxiaowei fenghaoran). Use all for all ten.")
    args = parser.parse_args()
    if args.density_users and not args.density_condition:
        parser.error("--density-users requires --density-condition")
    if args.density_condition:
        args.trace_sources = True
        if args.density_users == ["all"]:
            args.density_users = None
        elif not args.density_users:
            args.density_users = ["sunyuwei", "yuxiaowei", "fenghaoran"]
    if args.trace_sources:
        if args.dataset not in ("lifebench", "lifebench_dense", "lifebench_sparse") or args.system not in ("evermemos", "hindsight"):
            parser.error("--trace-sources requires a supported LifeBench dataset and hindsight or evermemos")
        if args.density_condition and args.dataset != "lifebench":
            parser.error("Near/Far sampling requires the unfiltered lifebench dataset")
        if args.stages is not None and args.stages != ["add", "search"]:
            parser.error("Source tracing runs add and search together in date order. Omit --stages.")
        args.stages = ["add", "search"]
        args.run_name = args.run_name or "trace-" + (args.density_condition or "all")

    print("\n[bold cyan]Loading configurations...[/bold cyan]")

    config_root = project_root / "config"

    # Load dataset configuration
    dataset_config_path = config_root / "datasets" / f"{args.dataset}.yaml"
    if not dataset_config_path.exists():
        print(f"[red]❌ Dataset config not found: {dataset_config_path}[/red]")
        return

    dataset_config = load_yaml(str(dataset_config_path))
    print(f"  ✅ Loaded dataset config: {args.dataset}")

    if "memory_language" in dataset_config:
        os.environ["MEMORY_LANGUAGE"] = dataset_config["memory_language"]

    # Load system configuration
    system_config_path = config_root / "systems" / f"{args.system}.yaml"
    if not system_config_path.exists():
        print(f"[red]❌ System config not found: {system_config_path}[/red]")
        return

    system_config = load_yaml(str(system_config_path))
    print(f"  ✅ Loaded system config: {args.system}")

    # Apply dataset-specific overrides
    if (
        "dataset_overrides" in system_config
        and args.dataset in system_config["dataset_overrides"]
    ):
        overrides = system_config["dataset_overrides"][args.dataset]
        system_config = deep_merge_config(system_config, overrides)
        print(f"  🔧 Applied dataset overrides for {args.dataset}")

    try:
        system_config = normalize_system_config(system_config)
    except ValueError as exc:
        print(f"[red]❌ Invalid system config: {exc}[/red]")
        return

    # Determine output directory (before builder so it can write logs into it)
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        if args.run_name:
            output_dir = project_root / "results" / f"{args.dataset}-{args.system}-{args.run_name}"
        else:
            output_dir = project_root / "results" / f"{args.dataset}-{args.system}"

    # Load dataset
    print(f"\n[bold cyan]Loading dataset: {args.dataset}[/bold cyan]")

    data_path = dataset_config["data"]["path"]
    if not Path(data_path).is_absolute():
        eval_data_path = (config_root.parent / "data" / data_path).resolve()
        if eval_data_path.exists():
            data_path = eval_data_path
        else:
            data_path = config_root.parent / data_path

    max_content_length = dataset_config.get("data", {}).get("max_content_length", None)

    dataset = load_dataset(
        args.dataset,
        str(data_path),
        max_content_length=max_content_length,
        dataset_format=dataset_config.get("data", {}).get("format"),
    )
    if args.trace_sources:
        from src.utils.source_recall import select_density
        from src.utils.source_trace import SourceTrace
        if args.density_condition:
            select_density(dataset, args.density_condition, args.density_users)
        trace = SourceTrace(output_dir, args.system, selection={
            "condition": args.density_condition if args.dataset == "lifebench" else args.dataset,
            "users": sorted(args.density_users or []),
            "from_conv": args.from_conv, "to_conv": args.to_conv,
            "smoke_questions": args.smoke_questions if args.smoke else None,
        })
        if args.system == "hindsight":
            sys.path.insert(0, str(project_root / "systems/hindsight/hindsight-api-slim"))

    print(
        f"  ✅ Loaded {len(dataset.samples)} conversations, {sum(len(s.qa_pairs) for s in dataset.samples)} QA pairs"
    )

    # Run system setup via builder (env script, docker, etc.)
    builder_config = system_config.get("builder")
    builder = None
    if builder_config:
        print("\n[bold cyan]Initializing memory system...[/bold cyan]")
        try:
            builder_system_config = dict(system_config)
            builder_system_config["output_dir"] = str(output_dir)
            if args.trace_sources and args.system == "evermemos":
                builder_system_config["api_host"] = "127.0.0.1"
            builder = create_builder(builder_config, builder_system_config, project_root=str(project_root))
            if not await builder.build():
                print("[red]❌ System initialization failed, aborting[/red]")
                return
            print("[green]✅ System initialized[/green]")
        except Exception as e:
            print(f"[red]❌ Builder error: {e}[/red]")
            return
    else:
        print("\n[yellow]⚠️ No builder configured, skipping system initialization[/yellow]")

    if args.trace_sources:
        system_config["_source_trace"] = trace
        if builder and args.system == "hindsight":
            system_config["_hindsight_memory"] = builder.config["_hindsight_memory"]

    print(f"\n[bold cyan]Initializing components...[/bold cyan]")

    system_config["dataset_name"] = args.dataset

    adapter = create_adapter(
        system_config["adapter"], system_config, output_dir=output_dir
    )
    print(f"  ✅ Created adapter: {adapter.get_system_info()['name']}")

    evaluator = None
    if not args.trace_sources:
        evaluator = create_evaluator(
            dataset_config["evaluation"]["type"], dataset_config["evaluation"]
        )
        print(f"  ✅ Created evaluator: {evaluator.get_name()}")

    filter_categories = dataset_config.get("evaluation", {}).get("filter_category", [])

    # Initialize tracker and global monitor based on system name
    per_op_tracker = None
    global_monitor = None
    if args.enable_tracker:
        system_tracker = get_tracker(args.system, system_config)
        if system_tracker is None:
            # Fallback to default tracker
            system_tracker = get_tracker("default", system_config)
            tracker_name = f"{args.system} (using default)"
        else:
            tracker_name = args.system
        print(f"\n[bold cyan]Initializing resource tracker for: {tracker_name}[/bold cyan]")
        global_monitor = GlobalMonitor(
            tracker=system_tracker,
            interval=args.tracker_interval,
            output_dir=output_dir,
        )
        global_monitor.start()
        print(f"  ✅ GlobalMonitor started (interval={args.tracker_interval}s)")
        per_op_tracker = PerOpTracker(
            backend=args.system,
            output_dir=output_dir,
            global_monitor=global_monitor,
        )

    pipeline = Pipeline(
        adapter=adapter,
        evaluator=evaluator,
        output_dir=output_dir,
        filter_categories=filter_categories,
        debug=args.debug,
        per_op_tracker=per_op_tracker,
        serial=args.serial,
    )

    print(f"  ✅ Created pipeline, output: {output_dir}")

    try:
        await pipeline.run(
            dataset=dataset,
            stages=args.stages,
            smoke_test=args.smoke,
            smoke_messages=args.smoke_messages,
            smoke_questions=args.smoke_questions,
            from_conv=args.from_conv,
            to_conv=args.to_conv,
        )
        if args.trace_sources:
            from src.utils.source_recall import report as report_sources
            report_sources(output_dir)

        print(f"\n[bold green]✨ Evaluation completed![/bold green]")
        print(f"Results saved to: [cyan]{output_dir}[/cyan]\n")

    finally:
        # Stop global monitor and save report
        if global_monitor:
            global_monitor.stop()
            report = global_monitor.get_report()
            print(f"\n[bold cyan]📊 Resource Summary ({report.get('system', 'unknown')})[/bold cyan]")
            summary = report.get("summary", {})
            if summary:
                print(f"  Peak Memory: {summary.get('peak_memory_mb', 'N/A')} MB")
                print(f"  Avg Memory: {summary.get('avg_memory_mb', 'N/A')} MB")
                print(f"  Peak CPU: {summary.get('peak_cpu_percent', 'N/A')}%")
                print(f"  Storage Delta: {summary.get('storage_delta_mb', 'N/A')} MB")
            print(f"  Timeline saved to: [cyan]{output_dir / 'tracker' / 'global_resource_timeline.json'}[/cyan]")

        if hasattr(adapter, "close"):
            await adapter.close()
        if hasattr(evaluator, "close"):
            await evaluator.close()
        if builder:
            await builder.cleanup()


if __name__ == "__main__":
    asyncio.run(main())
