Commissioning
=============

Helpers for bringing a new VISSS into operation, or for checking it after the
cameras were moved. They live in :mod:`VISSSlib.commissioning`.

Camera alignment
----------------

Goal: the sharp area (depth of field) of each camera lies horizontally in the
middle of the field of view of the other camera, and both cameras look at the
same height. :func:`VISSSlib.commissioning.alignCameras` checks this from one
leader and one follower file and reports how to move the cameras.

Workflow
^^^^^^^^

0. Set up or move the cameras and record a few minutes of snowfall (or
   particles dropped through the observation volume). Recording is usually
   started by hand, so the start times of the leader and follower files
   differ. The files must overlap in time and be complete.
1. Run level1detect for both files.
2. Estimate the camera rotation from scratch
   (:func:`VISSSlib.matching.manualRotationEstimate`). No daily metaRotation
   is needed.
3. Match the particles with this rotation.
4. Locate the sharp planes and derive the camera moves
   (:func:`VISSSlib.commissioning.alignmentReport`).
5. Move the cameras if needed and go back to 0.

On the acquisition computer, the settings file can be made from the
configuration of the acquisition software (``~/.visss.yaml`` and the config
file it names), see
:func:`VISSSlib.commissioning.settingsFromAcquisition`::

    python -m VISSSlib ui --acquisition

writes ``~/visss_products/<config name>/<config name>.yaml`` (with links to
the raw data in ``rawdata/``) and starts the UI with it. Check the
``calibration`` there: it is the last known value of the instrument
generation.

In the web UI (:doc:`ui`), open a deployment and choose *Camera alignment*.
On the command line::

    python -m VISSSlib commissioning.alignCameras settings.yaml \
        YYYYMMDD-HHMMSS YYYYMMDD-HHMMSS --skip-existing

The two times are the start times of the leader and the follower file. For
files with few particles add ``--min-samples4rot 10``. The
output (matched particles, ``alignment_<time>.png`` and
``alignment_<time>.yaml``) goes to ``pathQuicklooks`` with level
``commissioning`` or to ``--out-dir``. The level1detect files are written to
the normal product tree; level1match and metaRotation are not touched.

The YAML report also contains a ``rotate`` snippet that can be copied into the
``rotate`` section of the settings file as the prior of the regular
metaRotation processing.

Method
^^^^^^

Particles that are in the sharp plane of a camera have a large ``blur`` value
(variance of the Laplacian; large means sharp). The position of a particle
along the viewing axis of one camera comes from the other camera. For each
camera, the 90th percentile of blur is computed in 20 bins of that position
and a Gaussian with offset is fitted. Its centre is the sharp plane. A high
percentile is used because most particles are out of focus, so the median
hardly changes with position. The uncertainty comes from bootstrapping the
particles. A result is flagged as not clear if the contrast of the fit is
below 10 %, the uncertainty is above 5 % of the frame width, or the peak lies
at the edge of the field of view (then the offset is only a lower bound).

Directions
^^^^^^^^^^

The reference frame is right handed with :math:`z` pointing to the ground,
:math:`x = X_\textrm{L}`, :math:`z = Y_\textrm{L}` and
:math:`y = W - X_\textrm{F}` (:math:`W` frame width, see :doc:`matching`).
Hence the leader looks along :math:`-y` and sits on the :math:`+y` side of the
observation volume, the follower looks along :math:`-x` and sits on the
:math:`+x` side (assuming the camera images are not mirrored).

==========================  ===============================================
Result                      Move
==========================  ===============================================
leader sharp plane          follower sideways along :math:`y` by
:math:`\Delta y`            :math:`\Delta y`; positive: toward the leader's
                            side
follower sharp plane        leader sideways along :math:`x` by
:math:`\Delta x`            :math:`\Delta x`; positive: toward the
                            follower's side
vertical offset             follower by :math:`-O_{\textrm{f}z}` along
:math:`O_{\textrm{f}z}`     :math:`z`; :math:`O_{\textrm{f}z} < 0`: down
==========================  ===============================================

Pixels are converted to mm with ``calibration.slope`` [px/µm]. Roll and pitch
of the follower are reported, but not translated into moves.

.. warning::

   Check the signs once in the field: move one camera by a known amount
   (e.g. 5 mm) and repeat the analysis.

Exposure delay
--------------

:func:`VISSSlib.commissioning.analyzeExposureScan` estimates the delay
between exposure start and backlight flash from recordings at different
exposure times.

API
---

.. automodule:: VISSSlib.commissioning
   :members:
