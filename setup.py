import setuptools

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setuptools.setup(
    name="VISSSlib",
    use_scm_version={
        "version_scheme": "post-release",
        # only release tags (1.2.2), not e.g. the test data tag testdata-v0.6
        "git_describe_command": "git describe --dirty --tags --long --match [0-9]*",
    },
    author="Maximilian Maahn",
    description="VISSS processing library",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/maahn/VISSSlib",
    project_urls={
        "Bug Tracker": "https://github.com/maahn/VISSSlib/issues",
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: GNU General Public License v3 (GPLv3)",
        "Operating System :: OS Independent",
    ],
    package_dir={"": "src"},
    packages=setuptools.find_packages(where="src"),
    package_data={"VISSSlib": ["instruments/*.yaml", "instruments/generations/*.yaml"]},
    python_requires=">=3.11",
    install_requires=[
        "numpy",
        "scipy",
        "xarray",
        "dask[complete]",
        "pandas<3",  # pandas 3 (default "str" dtype, copy-on-write) not yet tested
        "pyyaml",
        "matplotlib",
        "bottleneck",
        "pillow",
        "addict",
        "opencv-python",
        "netcdf4",
        "ipywidgets",
        "trimesh",
        "scikit-image",
        "tqdm",
        "filterpy",
        "flox",
        "portalocker",
        "numba",
        "xarray-extras",
        "ninja",
        "image-packer",
        "flatten_dict",
        "pyOptimalEstimation",
        "vg",
        "manifold3d",
        "pangaeapy",
        "task-queue",
        "pytest",
        "ty",
        "loguru",
    ],
    extras_require={"ui": ["aiohttp"]},
    setup_requires=["setuptools_scm"],
)
# "opencv-python" -> conda version is not recognized
# https://stackoverflow.com/questions/57821903/setup-py-with-dependecies-installed-by-conda-not-pip
