#!/usr/bin/env python
"""
Reprocess broken files for one or more products/cameras/settings: clear
their ".broken.txt" sentinels and resubmit to the task queue.

Rationale (see the QC playbook, scripts/qc_report.py): code improvements
land in VISSSlib fairly often -- a .broken.txt sentinel written before a
fix can simply no longer reflect reality once the same command is run
again. Since generateAllCommands/submitCommands only generate commands
for what's actually missing (skipExisting=True by default), reprocessing
broken files is cheap and safe. So for any product beyond metaRotation
(which is a daily product, cheap enough to retry inline -- see
qc_report.py's own --no-retry-broken-metarotation), the fast, low-risk
move is: clear + resubmit everything broken first via the task queue,
THEN look at whatever comes back broken again -- not the other way
around. This is deliberately queue-based, unlike metaRotation, since
non-metaRotation products don't have metaRotation's serial
previous-day-carries-forward constraint and can run in parallel across
however many SLURM workers are already draining the queue.

This only prepares and submits the work -- it does not wait for the
queue to drain or inspect what's still broken afterward. Once the queue
is confirmed drained (see [[reference-task-queue-submission]] for why
"queue empty" alone isn't a valid done-signal), use
products.DataProductRange(...).reportBroken(withParents=True) to see
what's still genuinely broken and why.

Usage
-----
    python scripts/reprocess_broken.py \\
        --settings /projekt1/ag_maahn/VISSS_config/hyytiala2_v3.yaml \\
        --products leader_level1match \\
        --case 20190101-20260630 \\
        --queue /projekt6/ag_maahn/visss_task_queue_1.2_EXPRESS/

    # multiple settings files and products at once
    python scripts/reprocess_broken.py \\
        --settings hyytiala2_v3.yaml eriswil_v1.yaml \\
        --products leader_level1match leader_level2match \\
        --case 0 --queue /projekt6/ag_maahn/visss_task_queue_1.2_EXPRESS/
"""
import argparse
import sys

from loguru import logger

from VISSSlib import products


def reprocess(settingsFiles, camProducts, case, queue):
    """
    For each (settings, camera_product) pair: build a DataProductRange,
    report its current completeness, clear broken sentinels, and submit
    commands for whatever is now missing.

    Returns
    -------
    dict
        {f"{settings}_{camProduct}": DataProductRange} for every pair,
        so a caller can hold onto them (e.g. for reportBroken() later)
        the same way the interactive workflow this generalizes does.
    """
    p = {}
    for settings in settingsFiles:
        for camProduct in camProducts:
            camera, product = camProduct.split("_", 1)

            logger.disable("VISSSlib")
            p1 = products.DataProductRange(product, case, settings, queue, camera=camera)
            # clear broken sentinels BEFORE anything reads/caches
            # isComplete-family cached_properties (e.g. via allComplete
            # below) -- a .broken.txt sentinel counts as "not missing" for
            # isComplete, so caching it first would make submitCommands()
            # see a stale "already complete" for a day whose sentinel was
            # just removed, silently submitting nothing.
            p1.cleanUpBroken()
            logger.enable("VISSSlib")

            print(settings, p1.config.site, camProduct, "allComplete:", p1.allComplete)
            p[f"{settings}_{camProduct}"] = p1

            p1.submitCommands()
    return p


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--settings", nargs="+", required=True,
        help="One or more settings YAML files",
    )
    parser.add_argument(
        "--products", nargs="+", required=True,
        help="One or more camera_product pairs, e.g. "
        "leader_level1match follower_level1detect",
    )
    parser.add_argument(
        "--case", default="0",
        help="Number of days back, 'YYYYMMDD', or 'YYYYMMDD-YYYYMMDD' "
        "(default: '0', the full configured deployment range)",
    )
    parser.add_argument("--queue", required=True, help="Task queue directory")
    args = parser.parse_args()

    reprocess(args.settings, args.products, args.case, args.queue)

    print(
        "\nCommands submitted. Existing SLURM workers will drain the queue "
        "automatically -- do not touch SLURM/squeue/sbatch directly. Once "
        "drained, inspect what's still genuinely broken with e.g.:\n\n"
        "    p1 = VISSSlib.products.DataProductRange(product, case, settings, queue, camera=camera)\n"
        "    p1.reportBroken(withParents=True)\n"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
