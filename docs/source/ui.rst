Web UI
======

A web UI shows the processing status of deployments and starts jobs. The
same UI runs in two modes:

``local``
    On an instrument computer or a workstation. Jobs run as local processes
    with low priority (``nice``). Usually one deployment.
``slurm``
    On the institute server. Processing jobs are submitted with ``sbatch``;
    status scans still run locally, because they only read files.

metaRotation always runs locally, also in SLURM mode
(:data:`VISSSlib.ui.jobs.LOCAL_ONLY_LEVELS`): each day starts from the result
of the previous day, so the days must be processed one after the other and
SLURM gains nothing.

Install the extra and start it::

    pip install -e .[ui]
    python -m VISSSlib ui --config settings.yaml            # quick local start
    python -m VISSSlib ui --ui-settings ui.yaml             # with UI settings

Then open http://127.0.0.1:8094. Without login, the UI only listens on
localhost; for access from other computers set ``auth: true``, a shared
password with ``python -m VISSSlib ui --ui-settings ui.yaml --set-password``,
and ``sslCert``/``sslKey`` so that password and session cookie are not sent
unencrypted. The session cookie is then marked ``Secure``. After five failed
logins within 15 minutes, an address is refused until the oldest failure is
older than 15 minutes (kept in memory, reset by a UI restart). A self-signed
certificate (browsers warn once) is made with::

    openssl req -x509 -newkey rsa:3072 -nodes -days 1825 -subj "/CN=$(hostname -f)" \
        -addext "subjectAltName=DNS:$(hostname -f)" -keyout key.pem -out cert.pem

UI settings
-----------

All keys are optional (defaults in :mod:`VISSSlib.ui.settings`)::

    mode: slurm                 # local | slurm
    stateDir: ~/.local/state/visss   # jobs, logs, status snapshot, login
    statusDb: null              # status snapshot; default <stateDir>/status.sqlite
    host: 0.0.0.0
    port: 8094
    auth: true
    sslCert: cert.pem           # HTTPS; PEM certificate (with chain)
    sslKey: key.pem
    configs:                    # deployment settings files or patterns
      - /projekt1/ag_maahn/VISSS_config/*.yaml
    exclude: ["*_sphereCalibration_*", "*_vTEST*", "*.knownIssues.yaml"]
    statusDays: 30              # days of "refresh status"
    queues:                     # task queues; shared file system for SLURM
      reprocess: /projekt6/ag_maahn/visss_queue_reprocess
      scheduled: /projekt6/ag_maahn/visss_queue_scheduled
    workers: 2                  # workers per reprocess job
    localJobs: null             # processes per local worker
    localNice: 10
    umask: "002"               # jobs and cron lines: new files group-writable (quote it)
    group: ag_maahn             # cron lines run tick and UI with sg: group of new files
    slurm:
      partition: pq2
      cpusPerTask: 1
      nice: 10000
      timeLimit: null
      extraArgs: []

Keep ``stateDir`` on a local disk: the status snapshot is an SQLite file,
and SQLite on network file systems is unreliable. If the only local disk you
can write to is cleaned automatically (``/tmp``, ``/var/tmp``: files untouched
for some days are deleted), put ``stateDir`` on the network disk and only
``statusDb`` on the local one: the snapshot is rewritten all the time and can
be rebuilt with *Refresh all*, while the login, certificates and schedule in
``stateDir`` must not get lost. Relative paths are relative
to the UI settings file.

Pages
-----

Overview
    One card per deployment: last status scan, problems in the last
    ``statusDays`` days, last complete day of level1detect and allDone,
    running jobs. Live deployments come first, then the others, each by
    name. *Hide* moves a card to the collapsed list of hidden deployments
    at the bottom (kept in ``<stateDir>/overview.yaml``); hidden deployments
    stay reachable and the scheduler still handles them.
Calendar
    Days × levels and cameras, one colour per state (see
    :data:`VISSSlib.status.STATES`). All days of the deployment on one page,
    newest first, with a header row per month (``/d/<name>#mYYYYMM``); a
    click on a row opens the day.
Day
    What each camera recorded (level0, :func:`VISSSlib.status.level0Summary`):
    files, video size, recorded frames, gaps, restarts and an assessment,
    e.g. that a camera wrote only its keep-alive frames (one every 10 s), so
    level1detect rightly has no data. Then status per level and camera,
    file lists, reasons of broken files and the quicklooks of the day,
    grouped by product. Opening the page rescans that day.
Settings
    The YAML file, its validation with :func:`VISSSlib.tools.readSettings`,
    and the known issues. Both files can be edited: *Check* validates the new
    content and shows the changes as a diff; *Save* writes the file (no
    backup copies) and commits it with the given message if the file is in a
    git repository (e.g. VISSS_config). A save is refused if the file was
    changed by someone else since it was opened.
Camera alignment
    Pick a leader and a follower level0 file of a day (files that may still
    be recording are marked), run
    :func:`VISSSlib.commissioning.alignCameras` as a job, and see the camera
    moves, the plot and the ``rotate`` snippet. "Re-check after moving"
    starts the next round; earlier checks stay listed. See
    :doc:`commissioning`.
Reprocess
    Days (by default the whole deployment, ``start`` to ``end`` or today
    from the YAML), levels (processed one after the other) and whether
    existing files are redone. The job runs ``python -m VISSSlib reprocess`` on the UI
    computer: it queues the commands, keeps ``workers`` workers running
    (local processes or SLURM jobs named ``visss-worker-<queue>``), waits
    until the queue is drained, goes to the next level and finally sweeps
    once more over all levels. metaRotation is run by the job itself, day
    after day. One reprocess job per queue at a time, unless *Share the
    queue* is ticked: then both jobs wait until the queue is empty, which is
    refused for overlapping days of the same deployment. The day view links
    every level to this form with the level and all its children selected,
    and has a button to redraw the quicklooks of the day.
Queues
    Tasks, leased tasks, commands in progress and workers per queue; start
    workers; remove leftover entries (leased, output already there, no worker
    on it), which otherwise block the drain until their lease ends.
Schedule
    The scheduled processing (:mod:`VISSSlib.scheduler`), see below.
Jobs
    Jobs with state and log; running jobs can be stopped (on SLURM this
    runs ``scancel`` after a confirmation).

Scheduled processing
--------------------

One cron line of the processing user runs ``python -m VISSSlib scheduler.tick
--ui-settings ui.yaml`` every 10 minutes; a second one restarts the UI if it is
not running. The Schedule tab shows both lines and can install or remove them
(lines marked ``# VISSS-UI``; other crontab lines are kept). With ``group``
set, both run under ``sg <group>``, so the UI, its jobs, local workers and
SLURM jobs create files with that group, also files that are written to a
temporary directory and moved in (they keep their group, whatever the setgid
bit of the target directory says). Reinstall the lines after changing it. The schedule
itself lives in ``<stateDir>/schedule.yaml`` and is edited in the tab, so
changing it never rewrites the crontab. Each tick:

* starts the **nightly pass** (``passTimes``) of every active deployment
  (live, i.e. ``end: today``, plus ``allow``, minus ``deny``) as a local job:
  metaRotation of the last ``lookback`` days day after day, then the rest of
  the chain up to allDone into the ``scheduled`` queue (no duplicates). A
  failing metaRotation that needs ``tools.copyLastMetaRotation`` is only
  reported. The result of each pass is shown in the tab and on the overview;
* starts **workers** for the ``scheduled`` queue inside the time ``window``
  every ``checkEvery`` minutes (``startDelay`` minutes after a pass), up to
  ``maxWorkers``;
* sets a ``STOP`` file in the queue outside the window (``stopAtWindowEnd``)
  or while ``paused``: workers finish their task and lease nothing new. The
  Queues tab can set and remove it by hand for any queue;
* reads the **state files of the data sync** listed under ``syncStates``
  (deployment name -> absolute paths or glob patterns of the JSON files the
  sync writes after each run, e.g. ``/home/drops/syncdata/state/visss1_*_data@eri2.json``).
  When the newest run that finished with ``result: ok`` and copied data
  (``bytes > 0``) is newer than the last one seen, the cheap steps
  (``products.processRealtime``, including the quicklooks) run as a local
  job for the last ``realtimeDays`` days. The file content is not trusted:
  only ``finished``, ``result``, ``running`` and ``bytes`` are read.
  While a realtime job of the deployment still runs, the run is picked up at
  a later tick. This replaces a cron line running ``processRealtime``
  (e.g. ``visss_wrapper_drops.sh``) for that deployment;
* refreshes the **status snapshot** of a deployment when its data changed:

  - after a realtime job (at the next tick, ``realtimeDays``),
  - after a reprocess job started in the UI (the days of that job),
  - after a pass (``lookback``) once the ``scheduled`` queue is drained, or
    when the worker window closes with tasks left,
  - after tasks queued by hand (e.g. ``products.submitAll`` into one of the
    UI's queues), once that queue is drained. The deployment and the days
    are read from the queued commands.

  Ranges of one deployment are merged into one scan; dry runs are not
  followed by a scan. Processing outside the jobs and queues (e.g. a script
  run by hand) is not noticed: use *Refresh all* afterwards.

``dryRun: true`` (the default) only logs these decisions and makes the pass
report what it would do; nothing is processed, queued or started. All
decisions go to ``<stateDir>/scheduler.log``. By hand::

    python -m VISSSlib scheduler.pass settings.yaml --lookback 30 --queue Q --dry-run
    python -m VISSSlib scheduler.tick --ui-settings ui.yaml

Scale
-----

Pages read only one day or the status snapshot, never a whole deployment.
Tested with one year of a synthetic deployment (576 raw files a day plus
level1detect, 263,000 files): a status scan of the whole year takes about
12 s (as a background job); overview, calendar, day view and alignment pages
load in under 50 ms; the queue tab with 100,000 queued tasks in about 0.2 s.
Records that grow over time are limited: finished jobs older than 60 days are
deleted (the newest 200 are kept), the scheduler log is rotated at 5 MB, the
newest 200 pass results per deployment are kept.

Status
------

The status is derived from the files only, see :mod:`VISSSlib.status`::

    python -m VISSSlib status settings.yaml 20260101-20260131 --details

Problems that cannot be fixed are listed in ``<settings>.knownIssues.yaml``
next to the settings file and shown as *accepted*::

    - days: 20251201-20251205
      levels: [level1match, level2match]   # optional
      camera: leader                       # optional
      reason: camera blocked by snow

Reprocessing without the UI::

    python -m VISSSlib reprocess settings.yaml 20260101-20260131 \
        --levels level1match,level1track,level2match,level2track \
        --queue /path/to/queue --executor slurm --partition pq2 --nice 10000
    python -m VISSSlib quicklooks.redraw settings.yaml 20260110

API
---

.. automodule:: VISSSlib.status
   :members:

.. automodule:: VISSSlib.reprocess
   :members:

.. automodule:: VISSSlib.scheduler
   :members:

.. automodule:: VISSSlib.ui.executor
   :members:

.. automodule:: VISSSlib.ui.jobs
   :members:
