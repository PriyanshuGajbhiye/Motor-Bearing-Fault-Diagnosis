from prepare_data import FEATURE_COLUMNS


TIME_FEATURES = [

    "mean",

    "std",

    "rms",

    "peak",

    "peak_to_peak",

    "crest_factor",

    "skewness",

    "kurtosis"

]


FREQUENCY_FEATURES = [

    "dominant_frequency",

    "spectral_centroid",

    "low_band_power_ratio",

    "mid_band_power_ratio",

    "high_band_power_ratio"

]


GAIN_INVARIANT_FEATURES = [

    "crest_factor",

    "skewness",

    "kurtosis"

] + FREQUENCY_FEATURES


COMPACT_FEATURES = [

    "crest_factor",

    "kurtosis",

    "spectral_centroid",

    "low_band_power_ratio",

    "mid_band_power_ratio"

]


FEATURE_GROUPS = {

    "All Features": FEATURE_COLUMNS,

    "Time Domain": TIME_FEATURES,

    "Frequency Domain": FREQUENCY_FEATURES,

    "Gain Invariant": GAIN_INVARIANT_FEATURES,

    "Compact Invariant": COMPACT_FEATURES

}