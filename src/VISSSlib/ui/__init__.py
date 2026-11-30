"""
Web UI for VISSSlib: processing status, jobs and configs.

One UI for two modes:

* ``local``: the instrument computer or a workstation. Jobs run as local
  processes; usually one deployment.
* ``slurm``: the institute server. Jobs are submitted with ``sbatch``; all
  deployments of a config directory.

Status scans always run locally (they only read files). Needs the extra
``pip install VISSSlib[ui]`` (aiohttp). Start with ``python -m VISSSlib ui``.
"""
