"""Physical Simulation Contract (PSC) models, 7-D SI dimensional algebra, and span-grounded compiler."""

from psc_agent.contracts.dimensions import (
    DIM_MAP,
    DimError,
    SIDimension,
    SIQuantity,
    convert_to_si,
    derive_kinematic_viscosity,
    derive_velocity_from_reynolds,
    derive_viscosity_from_reynolds,
    dimensions_match,
    parse_quantity_text,
)
from psc_agent.contracts.models import (
    AmendRequest,
    ContractField,
    EvidenceSpan,
    ExternalAssetRef,
    NumericalDomainSpec,
    PSCContract,
    ParameterCategory,
    ProjectionKind,
    Provenance,
    classify_projection,
)

__all__ = [
    "AmendRequest",
    "ContractField",
    "DIM_MAP",
    "DimError",
    "EvidenceSpan",
    "ExternalAssetRef",
    "NumericalDomainSpec",
    "PSCContract",
    "ParameterCategory",
    "ProjectionKind",
    "Provenance",
    "SIDimension",
    "SIQuantity",
    "classify_projection",
    "convert_to_si",
    "derive_kinematic_viscosity",
    "derive_velocity_from_reynolds",
    "derive_viscosity_from_reynolds",
    "dimensions_match",
    "parse_quantity_text",
]
