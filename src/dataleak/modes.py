"""Encoder groups shared by cached and uncached scans and the command line."""

REVIEW_MODES = (
    "priority",
    "micro",
    "robust",
    "joint",
    "precise",
    "consensus",
    "footprint",
    "shear",
    "native",
    "extended",
)
CROP_MODES = ("tiny", *REVIEW_MODES)
CACHE_MODES = ("efficient", *CROP_MODES)
DENSE_MODES = ("retrieve", *CACHE_MODES)
ENCODERS = (
    "classic",
    "exact",
    "dinov2",
    "clip",
    "both",
    "fusion",
    "local",
    "hybrid",
    "adaptive",
    "adaptive-glue",
    "generalize",
    "generalize-angle",
    "rectify",
    *DENSE_MODES,
)
