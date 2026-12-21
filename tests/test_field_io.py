"""Unit tests for ASCII and binary OpenFOAM field reader (`field_io.py`)."""

import struct
from pathlib import Path

import numpy as np

from psc_agent.openfoam.field_io import read_foam_field


def test_read_binary_scalar_and_vector_fields_with_brace_byte_in_payload(tmp_path: Path):
    # Construct a float64 whose IEEE-754 little-endian bytes deliberately include 0x7d ('}')
    # to verify binary boundaryField walker never confuses float payload with closing brace.
    tricky_val = struct.unpack("<d", b"\x00\x00\x7d\x7b\x00\x00\xf0\x3f")[0]
    internal_vals = np.array([0.0, 0.5, 1.0, tricky_val], dtype="<f8")
    patch_vals = np.array([tricky_val, 0.25], dtype="<f8")

    hdr = (
        b"FoamFile\n{\n    format      binary;\n    class       volScalarField;\n"
        b'    location    "0.1";\n    object      alpha.water;\n}\n'
        b"dimensions      [0 0 0 0 0 0 0];\n"
        b"internalField   nonuniform List<scalar> \n4\n("
    )
    tail = (
        b")\n;\nboundaryField\n{\n"
        b"    inlet { type fixedValue; value nonuniform List<scalar> 2("
        + patch_vals.tobytes()
        + b"); }\n"
        b"    walls { type zeroGradient; }\n"
        b"    top { type fixedValue; value uniform 0.0; }\n"
        b"}\n"
    )
    p_sca = tmp_path / "alpha.water"
    p_sca.write_bytes(hdr + internal_vals.tobytes() + tail)

    fd = read_foam_field(p_sca)
    assert fd.foam_class == "volScalarField"
    assert fd.dimensions == (0, 0, 0, 0, 0, 0, 0)
    assert np.allclose(fd.internal, internal_vals, rtol=0, atol=0)
    assert np.allclose(fd.boundary["inlet"], patch_vals, rtol=0, atol=0)
    assert fd.boundary["walls"] is None
    assert fd.boundary["top"] == 0.0

    # Binary volVectorField (float64)
    vec_vals = np.array([[1.0, -2.0, tricky_val], [0.1, 0.2, 0.3]], dtype="<f8")
    p_vec = tmp_path / "U"
    p_vec.write_bytes(
        b"FoamFile { format binary; class volVectorField; object U; }\n"
        b"dimensions [0 1 -1 0 0 0 0];\n"
        b"internalField nonuniform List<vector> 2("
        + vec_vals.tobytes()
        + b");\nboundaryField { walls { type noSlip; } }\n"
    )
    fv = read_foam_field(p_vec)
    assert fv.foam_class == "volVectorField"
    assert fv.internal.shape == (2, 3)
    assert np.allclose(fv.internal, vec_vals, rtol=0, atol=0)
