"""Noesis 3D/4D Eviction-Aware Sidecar: SO(8), GDN+Dual-Read+WHT-64, Tier-3 Hierarchical MLI, Vector-Cayley."""
from o1_engram_retrofit.sidecar.wy import (
    gated_delta_rule_prepare_state,
    gated_delta_rule_readout,
    gated_delta_rule_sequential_fp32,
    gated_delta_rule_wy_fp32,
)
from o1_engram_retrofit.sidecar.axis_z_so8 import AxisZSO8, SO8State
from o1_engram_retrofit.sidecar.hierarchical_bank import HierarchicalMLIBank
from o1_engram_retrofit.sidecar.mli import Tier3LatentMLI
from o1_engram_retrofit.sidecar.axis_w_gdn import AxisWGDN, GDNState
from o1_engram_retrofit.sidecar.cayley import PostNormTanhGate, VectorCayleyInjector
from o1_engram_retrofit.sidecar.attachment import (
    NoesisSidecar,
    O1MemoryRuntime,
    SidecarConfig,
    SidecarStreamingState,
)

__all__ = [
    "gated_delta_rule_wy_fp32",
    "gated_delta_rule_sequential_fp32",
    "gated_delta_rule_prepare_state",
    "gated_delta_rule_readout",
    "AxisZSO8",
    "SO8State",
    "HierarchicalMLIBank",
    "Tier3LatentMLI",
    "AxisWGDN",
    "GDNState",
    "VectorCayleyInjector",
    "PostNormTanhGate",
    "SidecarConfig",
    "SidecarStreamingState",
    "NoesisSidecar",
    "O1MemoryRuntime",
]
