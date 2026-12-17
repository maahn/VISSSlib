import os
import socket
import sys

from loguru import logger as log

from . import (
    av,
    commissioning,
    detection,
    distributions,
    files,
    fixes,
    level3,
    matching,
    metadata,
    products,
    quicklooks,
    status,
    tools,
    tracking,
)


@log.catch(reraise=True)
def main():
    """Main entry point for the VISSS processing pipeline."""

    print(f"{sys.executable} {sys.version} {os.getpid()} {socket.gethostname()}")

    parser = tools._create_parser()
    args = parser.parse_args()

    cmd = args.command

    # Detection commands
    if cmd == "detection.detectParticles":
        detection.detectParticles(
            args.fname, args.settings, skipExisting=args.skip_existing
        )

    # Distribution commands
    elif cmd == "distributions.createLevel2detect":
        distributions.createLevel2detect(
            args.case,
            args.camera,
            args.settings,
            skipExisting=args.skip_existing,
        )

    elif cmd == "distributions.createLevel2match":
        distributions.createLevel2match(
            args.case, args.settings, skipExisting=args.skip_existing
        )

    elif cmd == "distributions.createLevel2track":
        distributions.createLevel2track(
            args.case, args.settings, skipExisting=args.skip_existing
        )

    # Level 3 commands
    elif cmd == "level3.retrieveCombinedRiming":
        level3.retrieveCombinedRiming(
            args.case, args.settings, skipExisting=args.skip_existing
        )

    # Matching commands
    elif cmd == "matching.createMetaRotation":
        matching.createMetaRotation(
            args.case, args.settings, skipExisting=args.skip_existing
        )

    elif cmd == "matching.matchParticles":
        matching.matchParticles(
            args.fname, args.settings, skipExisting=args.skip_existing
        )

    # Metadata commands
    elif cmd == "metadata.createEvent":
        metadata.createEvent(
            args.case,
            args.camera,
            args.settings,
            skipExisting=args.skip_existing,
        )

    elif cmd == "metadata.createMetaFrames":
        metadata.createMetaFrames(
            args.case,
            args.camera,
            args.settings,
            skipExisting=args.skip_existing,
        )

    # Products commands
    elif cmd == "products.processAll":
        products.processAll(args.case, args.settings, skipExisting=args.skip_existing)

    elif cmd == "products.processRealtime":
        products.processRealtime(args.case, args.settings, args.skip_existing)

    elif cmd == "products.submitAll":
        products.submitAll(args.case, args.settings, args.task_queue)

    # Quicklook commands
    elif cmd == "quicklooks.createLevel1detectQuicklook":
        quicklooks.createLevel1detectQuicklook(
            args.case,
            args.camera,
            args.settings,
            skipExisting=args.skip_existing,
        )

    elif cmd == "quicklooks.createLevel1matchParticlesQuicklook":
        quicklooks.createLevel1matchParticlesQuicklook(
            args.case, args.settings, skipExisting=args.skip_existing
        )

    elif cmd == "quicklooks.metaRotationQuicklook":
        quicklooks.metaRotationQuicklook(
            args.case, args.settings, skipExisting=args.skip_existing
        )

    elif cmd == "quicklooks.metaFramesQuicklook":
        quicklooks.metaFramesQuicklook(
            args.case,
            args.camera,
            args.settings,
            skipExisting=args.skip_existing,
        )

    elif cmd == "quicklooks.level0Quicklook":
        quicklooks.level0Quicklook(
            args.case, "all", args.settings, skipExisting=args.skip_existing
        )

    elif cmd == "quicklooks.metaRotationYearlyQuicklook":
        quicklooks.metaRotationYearlyQuicklook(args.year, args.settings)

    # Reprocessing
    elif cmd == "reprocess":
        from . import reprocess

        if args.executor == "slurm":
            workers = reprocess.SlurmWorkers(
                args.queue,
                partition=args.partition,
                cpusPerTask=args.cpus_per_task,
                nice=args.nice,
                timeLimit=args.time,
            )
        else:
            workers = reprocess.LocalWorkers(args.queue, nJobs=args.n_jobs)
        res = reprocess.reprocess(
            args.settings,
            args.case,
            args.levels.split(","),
            args.queue,
            workers,
            nWorkers=args.workers,
            camera=args.camera,
            skipExisting=not args.force,
            withParents=args.with_parents,
            dryRun=args.dry_run,
            maxPasses=args.max_passes,
            pollSeconds=args.poll_seconds,
            retryBroken=args.retry_broken,
        )
        print(res)
        if any(res.get("broken", {}).values()):
            sys.exit(1)

    elif cmd == "quicklooks.redraw":
        from . import reprocess

        res = reprocess.redrawQuicklooks(
            args.settings, args.case, skipExisting=args.skip_existing
        )
        for k, v in res.items():
            print(f"{k}: {v}")
        if any(v != "ok" for v in res.values()):
            sys.exit(1)

    # Scheduler
    elif cmd in ["scheduler.tick", "scheduler.pass"]:
        from . import scheduler

        scheduler.main(args)

    # Web UI
    elif cmd == "ui":
        from .ui import app

        app.main(args)

    # Status
    elif cmd == "status":
        import pandas as pd

        store = status.StatusStore(args.db) if args.db else None
        levels = args.levels.split(",") if args.levels else None
        df = status.scan(args.settings, args.case, levels=levels, store=store)
        with pd.option_context("display.max_rows", None, "display.width", 200):
            if args.details:
                print(df.drop(columns=["newest"]).to_string(index=False))
            print(status.summary(df))

    elif cmd == "commissioning.settingsFromAcquisition":
        fname, _ = commissioning.settingsFromAcquisition(
            args.visss_yaml, workDir=args.work_dir
        )
        print(fname)

    # Commissioning commands
    elif cmd == "commissioning.alignCameras":
        report = commissioning.alignCameras(
            args.settings,
            args.leader_time,
            args.follower_time,
            outDir=args.out_dir,
            skipExisting=args.skip_existing,
            seedKwargs=(
                {"minSamples4rot": args.min_samples4rot}
                if args.min_samples4rot
                else None
            ),
        )
        print("\n".join(report["moves"]))
        print(f"report: {report['files']['report']}")

    # Tracking commands
    elif cmd == "tracking.trackParticles":
        tracking.trackParticles(
            args.fname, args.settings, skipExisting=args.skip_existing
        )

    # Tools commands
    elif cmd == "tools.copyLastMetaRotation":
        tools.copyLastMetaRotation(args.settings, args.from_case, args.to_case)

    elif cmd == "tools.showSettings":
        print(tools.showSettings(args.settings, redundant=args.redundant))

    elif cmd == "tools.reportLastFiles":
        output = tools.reportLastFiles(args.settings)
        print(output)

    # Worker
    elif cmd == "worker":
        assert os.path.isdir(
            args.task_queue
        ), f"Queue directory not found: {args.task_queue}"
        n_jobs = args.n_jobs if args.n_jobs is not None else os.cpu_count()
        tools.workers(args.task_queue, nJobs=n_jobs, waitTime=60)

    return 0


sys.exit(main())
