# SPDX-License-Identifier: Apache-2.0
"""Optional infer-ops integration. Importing this module does not load torch or CANN."""

import os

DOMAINS = ("QUANT", "GDN", "COMM_NORM", "DSPARK", "ATTENTION", "MOE", "SPLIT")


def enabled_domains():
    return frozenset(name for name in DOMAINS if os.getenv("INFER_TURBO_ENABLE_INFER_OPS_" + name) == "1")
