Configuration files
===================

Every deployment (one site, for one period) is described by a YAML
settings file (see ``sample.yaml`` in the repository root for a complete,
annotated example). It only needs to hold what is specific to the
deployment: values of the code, of the VISSS generation and of the physical
instrument come from other layers.

Settings layers
---------------

:func:`VISSSlib.tools.readSettings` merges, lowest precedence first
(:mod:`VISSSlib.layers`):

1. :data:`VISSSlib.tools.DEFAULT_SETTINGS` -- defaults of the code.
2. The **generation profile** ``src/VISSSlib/instruments/generations/<visssGen>.yaml``
   -- values that depend on the VISSS generation, e.g. the coefficients of the
   complexity-riming relation (``level2.complexityCoefficients``) and the
   initial size-velocity relation of the tracking
   (``level1track.velocityGuess``). The blur threshold table of each
   generation is in :data:`VISSSlib.blurTables.GENERATION_BLUR_TABLES`.
3. The **instrument** ``src/VISSSlib/instruments/<instrument>.yaml``, if the
   deployment sets ``instrument`` (a name, or a path relative to the
   deployment file). It describes one physical VISSS, period by period::

       generation: visss3
       periods:
         "2023-11-01":
           cameras: {leader: H2212557, follower: H2212528}
           settings:            # any settings keys
             model: M2050
             calibration: {slope: 0.0214096, slope_err: 0.00010}
         "2024-11-11":         # follower replaced, same lens
           cameras: {leader: H2212528, follower: H2750517}

   A period's settings update those of the earlier periods. The deployment
   gets the period valid at its ``start``; if the hardware changes before
   its ``end``, loading fails, so split the deployment at that date. The
   instrument sets ``visssGen`` and, unless the deployment sets them,
   ``leader``/``follower`` (``leader_<serial>``); a deployment's own
   ``leader``/``follower`` (also old names like ``trigger_S1145792``) must
   have the instrument's serial numbers. Instruments are part of VISSSlib
   (versioned with the code that uses them); use a path for an instrument
   that is not.
4. The files in the deployment's ``include`` list (paths relative to the
   deployment file, ``~`` allowed), e.g. to keep the long ``rotate`` list or
   credentials out of the main file.
5. The deployment file itself.

Every key is replaced by the higher layer, except ``dataFixes``, which is the
union of all layers. Strings may refer to environment variables as
``${NAME}`` (e.g. ``aux.ARM.user: ${VISSS_ARM_USER}``); loading fails if the
variable is not set.

``python -m VISSSlib tools.showSettings settings.yaml`` prints the merged
settings and the files they come from; with ``--redundant`` it lists the
keys of the deployment file that only repeat the value they would get
anyway and can be removed. The instrument name is written to the global
attribute ``instrument`` of the netCDF files.

Required top-level keys
-----------------------------

.. list-table::
   :header-rows: 1
   :widths: 20 60

   * - Key
     - Description
   * - computers
     - List of computer hostnames where the data was collected (one per
       camera, same order as ``leader``/``follower``)
   * - fps
     - Camera frame rate (frames per second)
   * - frame_height
     - Image height in pixels
   * - frame_width
     - Image width in pixels
   * - leader
     - Camera ID for the leader camera (e.g. ``leader_S1145792``)
   * - follower
     - Camera ID for the follower camera
   * - nThreads
     - Number of parallel acquisition threads per camera, or ``null`` for
       single-threaded acquisition (changes the level0 filename pattern,
       see :doc:`files`)
   * - path
     - Base path template for level0 (raw) input data; contains a
       ``{level}`` placeholder
   * - pathOut
     - Base path template for processed output data; also templated with
       ``{level}`` (and ``{version}``, ``{site}``)
   * - pathQuicklooks
     - Base path template for quicklook images; same templating
   * - visssGen
     - Instrument generation (``visss``, ``visss2``, ``visss3``), selects the
       generation profile; set by ``instrument`` if given
   * - site
     - Deployment site identifier, conventionally three letters
   * - start
     - Start date of the deployment period (inclusive)
   * - end
     - End date of the deployment period (inclusive), or the literal
       string ``"today"`` for an ongoing deployment
   * - name
     - Human-readable deployment name
   * - model
     - Camera model name, e.g. ``M1280``; default from the generation profile

``path``/``pathOut``/``pathQuicklooks`` are resolved relative to the
settings file's own directory if not already absolute, and ``$HOSTNAME``
in any of them is expanded to the current machine's hostname (useful when
the same settings file is shared across acquisition and processing
machines with different local data roots).

.. note::

   ``sample.yaml`` also sets a top-level ``resolution`` key, but no code
   in VISSSlib actually reads it — :func:`~VISSSlib.tools.readSettings`
   warns about it on every load ("not in the default settings and might
   be unused"). The real pixel-to-metric conversion is
   ``calibration.slope`` below, not ``resolution``. Likely a leftover from
   an earlier config layout; safe to omit in a new settings file.

Optional settings groups
------------------------------

These nest under their own top-level key and default to the values in
:data:`VISSSlib.tools.DEFAULT_SETTINGS` if omitted — only override what a
given deployment actually needs to change.

.. list-table::
   :header-rows: 1
   :widths: 20 60

   * - Key
     - Description
   * - instrument, include
     - Physical VISSS and further settings files, see `Settings layers`_.
   * - calibration
     - ``slope``/``slope_err``: the pixel-to-metric conversion factor
       [px/µm], obtained empirically per instrument — see :doc:`calibration`.
       Normally set by the instrument.
   * - rotate
     - Per-period camera misalignment priors
       (``camera_phi``/``camera_theta``/``camera_Ofz`` and their errors,
       keyed by ``YYYYMMDD-HHMMSS``), used as a fallback before a
       ``metaRotation`` product exists for a period — see :doc:`metaRotation`.
   * - dataFixes
     - List of named workarounds to enable for this deployment's known raw
       data issues (e.g. ``captureIdOverflows``, ``makeCaptureTimeEven``) —
       see :doc:`fixes` for which names actually do something.
   * - frameMappingExclude
     - Days (``YYYYMMDD`` or ``YYYYMMDD-YYYYMMDD``) for which the dataFix
       ``frameMapping`` is not applied. Default: none.
   * - frameMappingFallback
     - ``true``: a file for which level1match fails with the frame mapping is
       processed once more without it (output attribute
       ``mosaicFrameMapping = "fallback"``). Default: ``false``. See
       :doc:`fixes`.
   * - frameMappingFallbackFixes
     - dataFixes to use for that second attempt, e.g.
       ``makeCaptureTimeEven``. Default: none.
   * - quality
     - Thresholds used across Level 1/2 processing to flag/exclude data:
       blocked-camera and blowing-snow pixel ratios, the minimum
       :doc:`matching` match score, minimum track length, etc.
   * - level1detect
     - Detailed knobs for the particle-detection CV pipeline (background
       subtractor parameters, size/blur/contrast thresholds, ...) — see
       :doc:`detection`. Rarely needs changing per deployment beyond the
       defaults.
   * - level1match / level2
     - ``processL1match``/``processL2detect`` toggle whether the
       stereo-matching branch and the single-camera Level 2 product are
       produced at all for this deployment (e.g. skip matching entirely
       for a single-camera setup); ``level2.freq`` sets the Level 2 time
       resolution (default ``"1min"``).
   * - level2.blurScaleFromOtherCamera, level2.blurTable
     - Blur threshold of ``level2detect`` (see :doc:`distributions`).
       ``blurTable`` names a deployment specific table in
       :data:`VISSSlib.blurTables.BLUR_TABLES` (e.g. ``hyytiala2_v4``) that
       replaces the table of the VISSS generation
       (:data:`VISSSlib.blurTables.GENERATION_BLUR_TABLES`), needed when a camera pair
       has a different image contrast. ``blurScaleFromOtherCamera: true``
       scales the table of the fainter camera with the hourly sharpness of
       the other camera; makes ``level2detect`` depend on ``level1detect`` of
       both cameras.
   * - level3.combinedRiming
     - ``processRetrieval`` toggle, plus the quality gate for running it
       (``maxTemp``, ``minZe``, ``minNParticles``) — see :doc:`level3`.
   * - aux
     - Where to fetch the external radar/meteo data the riming retrieval
       needs (``aux.radar.source``, ``aux.meteo.source``, and
       per-source paths/credentials) — see :doc:`level3`.
   * - logo
     - Path to an image overlaid on quicklook figures
       (:func:`VISSSlib.tools.savefig`); omit for no logo.
   * - badData
     - List of periods that are known to be bad, each with ``start``,
       ``end`` (``YYYYMMDD-HHMMSS``), ``reason`` and optionally ``products``
       (levels, e.g. ``["level1match", "level2detect"]``; default all).
       ``products.DataProduct`` marks the listed levels as broken
       (``.broken.txt`` containing the reason, existing outputs are
       replaced) and children inherit this, so no check is needed in the
       processing routines. Levels not listed are processed as usual (e.g.
       ``level1detect``). Daily levels are flagged as whole days (the day
       of ``end`` is not included), per-file levels by their exact time.
       Example: the missed frames at Ny-Alesund 12 Aug - 11 Sep 2025 in
       ``nyaalesund_v6``.
   * - movieExtension, newFileInt, dirMode, fileMode, goodFiles
     - Lower-level knobs (raw video container format, expected seconds
       per level0 file, created-file permissions, a manual
       known-good-files override) — see the docstrings in
       :doc:`tools` (:data:`VISSSlib.tools.DEFAULT_SETTINGS`) for exact
       defaults and semantics.
