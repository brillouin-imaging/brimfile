#!/usr/bin/env python3
"""Generate MATLAB wrappers, enums, functionSignatures.json, and check API parity.

This script implements the hybrid code-generation layer for the brimfile MATLAB
toolbox (under ``MATLAB/brimfile/``):

1. Auto-generates all 16 MATLAB ``enumeration`` classes directly from Python
   ``Enum`` definitions in ``src/brimfile``.
2. Auto-generates simple 1-to-1 pass-through submodule functions
   (``+physics``, ``+fitting_models``, ``+metadata``, ``+validation``,
   ``+subtypes``).
3. Introspects all MATLAB public classes and functions (both generated and
   hand-written) to emit:
   - ``MATLAB/brimfile/toolbox/resources/functionSignatures.json``
   - ``MATLAB/brimfile/buildUtilities/toolboxSpecification.m``
4. Verifies full public API parity between ``src/brimfile`` and
   ``MATLAB/brimfile/toolbox/+brimfile`` (excluding explicitly documented
   non-public / async / deprecated / converter symbols).

Usage:
    python scripts/generate_matlab_wrappers.py            # generate files
    python scripts/generate_matlab_wrappers.py --check    # verify freshness + parity
    python scripts/generate_matlab_wrappers.py --skip-parity  # generate before hand-written files exist
"""

from __future__ import annotations

import argparse
import enum
import importlib
import inspect
import json
import re
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
MATLAB_ROOT = REPO_ROOT / "MATLAB" / "brimfile"
TOOLBOX_DIR = MATLAB_ROOT / "toolbox"
PKG_DIR = TOOLBOX_DIR / "+brimfile"
BUILD_UTILS_DIR = MATLAB_ROOT / "buildUtilities"
FUNC_SIGS_PATH = TOOLBOX_DIR / "resources" / "functionSignatures.json"
SPEC_PATH = BUILD_UTILS_DIR / "toolboxSpecification.m"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


@dataclass(frozen=True)
class EnumSpec:
    matlab_rel_path: str
    matlab_fqn: str
    python_module: str
    python_attr_path: tuple[str, ...]
    summary: str
    description: str
    see_also: tuple[str, ...]


ENUM_SPECS: tuple[EnumSpec, ...] = (
    EnumSpec(
        matlab_rel_path="StoreType.m",
        matlab_fqn="brimfile.StoreType",
        python_module="brimfile.file_abstraction",
        python_attr_path=("StoreType",),
        summary="Storage backend types for brim files",
        description="StoreType selects the storage backend when opening or creating a File.",
        see_also=("File", "SubType"),
    ),
    EnumSpec(
        matlab_rel_path="Quantity.m",
        matlab_fqn="brimfile.Quantity",
        python_module="brimfile.analysis_results",
        python_attr_path=("AnalysisResults", "Quantity"),
        summary="Brillouin analysis quantities",
        description=(
            "Quantity identifies fitted or computed physical quantities "
            "exposed by AnalysisResults."
        ),
        see_also=("AnalysisResults", "PeakType", "FitModel"),
    ),
    EnumSpec(
        matlab_rel_path="PeakType.m",
        matlab_fqn="brimfile.PeakType",
        python_module="brimfile.analysis_results",
        python_attr_path=("AnalysisResults", "PeakType"),
        summary="Brillouin spectral peak types",
        description=(
            "PeakType selects AntiStokes, Stokes, or average peaks in "
            "AnalysisResults."
        ),
        see_also=("AnalysisResults", "Quantity", "FitModel"),
    ),
    EnumSpec(
        matlab_rel_path="FitModel.m",
        matlab_fqn="brimfile.FitModel",
        python_module="brimfile.fitting_models",
        python_attr_path=("FitModel",),
        summary="Spectral line-shape fitting models",
        description=(
            "FitModel specifies the spectral lineshape model stored on an "
            "AnalysisResults group or passed to fitting_models.get_fit_model."
        ),
        see_also=("AnalysisResults", "Quantity", "PeakType"),
    ),
    EnumSpec(
        matlab_rel_path="MetadataType.m",
        matlab_fqn="brimfile.MetadataType",
        python_module="brimfile.metadata.schema",
        python_attr_path=("Type",),
        summary="Top-level metadata sections in the brim schema",
        description=(
            "MetadataType identifies metadata groups when reading or writing "
            "metadata with Metadata.to_dict and Metadata.add."
        ),
        see_also=("Metadata", "MetadataItem", "MetadataItemValidity"),
    ),
    EnumSpec(
        matlab_rel_path="MetadataItemValidity.m",
        matlab_fqn="brimfile.MetadataItemValidity",
        python_module="brimfile.metadata.types",
        python_attr_path=("MetadataItemValidity",),
        summary="Validation status values for MetadataItem",
        description=(
            "MetadataItemValidity indicates the schema validation result "
            "assigned to a MetadataItem."
        ),
        see_also=("MetadataItem", "Metadata", "MetadataType"),
    ),
    EnumSpec(
        matlab_rel_path="SubType.m",
        matlab_fqn="brimfile.SubType",
        python_module="brimfile.subtypes.constants",
        python_attr_path=("SubType",),
        summary="Supported brim file subtypes",
        description=(
            "SubType identifies the optional brim file subtype declared at "
            "the root of a File."
        ),
        see_also=("File", "StoreType"),
    ),
    EnumSpec(
        matlab_rel_path="ValidationLevel.m",
        matlab_fqn="brimfile.ValidationLevel",
        python_module="brimfile.validation.main",
        python_attr_path=("ValidationLevel",),
        summary="Severity levels for brim file validation issues",
        description=(
            "ValidationLevel classifies the severity of ValidationError "
            "entries returned by File.validate."
        ),
        see_also=("ValidationError", "ValidationType", "File"),
    ),
    EnumSpec(
        matlab_rel_path="ValidationType.m",
        matlab_fqn="brimfile.ValidationType",
        python_module="brimfile.validation.main",
        python_attr_path=("ValidationType",),
        summary="Categories of brim file validation errors",
        description=(
            "ValidationType categorizes structural or schema issues reported "
            "in ValidationError entries."
        ),
        see_also=("ValidationError", "ValidationLevel", "File"),
    ),
    EnumSpec(
        matlab_rel_path="+metadata/ImmersionMedium.m",
        matlab_fqn="brimfile.metadata.ImmersionMedium",
        python_module="brimfile.metadata.schema",
        python_attr_path=("ImmersionMedium",),
        summary="Allowed values for Optics.Immersion_medium metadata",
        description=(
            "ImmersionMedium enumerates controlled vocabulary values for the "
            "Optics.Immersion_medium metadata field."
        ),
        see_also=("brimfile.Metadata", "brimfile.MetadataType"),
    ),
    EnumSpec(
        matlab_rel_path="+metadata/SignalType.m",
        matlab_fqn="brimfile.metadata.SignalType",
        python_module="brimfile.metadata.schema",
        python_attr_path=("SignalType",),
        summary="Allowed values for Brillouin.Signal_type metadata",
        description=(
            "SignalType enumerates controlled vocabulary values for the "
            "Brillouin.Signal_type metadata field."
        ),
        see_also=("brimfile.Metadata", "brimfile.MetadataType"),
    ),
    EnumSpec(
        matlab_rel_path="+metadata/PhononsMeasured.m",
        matlab_fqn="brimfile.metadata.PhononsMeasured",
        python_module="brimfile.metadata.schema",
        python_attr_path=("PhononsMeasured",),
        summary="Allowed values for Brillouin.Phonons_measured metadata",
        description=(
            "PhononsMeasured enumerates controlled vocabulary values for the "
            "Brillouin.Phonons_measured metadata field."
        ),
        see_also=("brimfile.Metadata", "brimfile.MetadataType"),
    ),
    EnumSpec(
        matlab_rel_path="+metadata/PolarizationProbedAnalyzed.m",
        matlab_fqn="brimfile.metadata.PolarizationProbedAnalyzed",
        python_module="brimfile.metadata.schema",
        python_attr_path=("PolarizationProbedAnalyzed",),
        summary="Allowed values for Brillouin.Polarization_probed_analyzed",
        description=(
            "PolarizationProbedAnalyzed enumerates controlled vocabulary "
            "values for Brillouin.Polarization_probed_analyzed."
        ),
        see_also=("brimfile.Metadata", "brimfile.MetadataType"),
    ),
    EnumSpec(
        matlab_rel_path="+metadata/ScanningStrategy.m",
        matlab_fqn="brimfile.metadata.ScanningStrategy",
        python_module="brimfile.metadata.schema",
        python_attr_path=("ScanningStrategy",),
        summary="Allowed values for Acquisition.Scanning_strategy metadata",
        description=(
            "ScanningStrategy enumerates controlled vocabulary values for "
            "the Acquisition.Scanning_strategy metadata field."
        ),
        see_also=("brimfile.Metadata", "brimfile.MetadataType"),
    ),
    EnumSpec(
        matlab_rel_path="+metadata/SpectrometerType.m",
        matlab_fqn="brimfile.metadata.SpectrometerType",
        python_module="brimfile.metadata.schema",
        python_attr_path=("SpectrometerType",),
        summary="Allowed values for Spectrometer.Type metadata",
        description=(
            "SpectrometerType enumerates controlled vocabulary values for "
            "the Spectrometer.Type metadata field."
        ),
        see_also=("brimfile.Metadata", "brimfile.MetadataType"),
    ),
    EnumSpec(
        matlab_rel_path="+metadata/DetectorType.m",
        matlab_fqn="brimfile.metadata.DetectorType",
        python_module="brimfile.metadata.schema",
        python_attr_path=("DetectorType",),
        summary="Allowed values for Spectrometer.Detector_type metadata",
        description=(
            "DetectorType enumerates controlled vocabulary values for the "
            "Spectrometer.Detector_type metadata field."
        ),
        see_also=("brimfile.Metadata", "brimfile.MetadataType"),
    ),
)


def help_case(name: str) -> str:
    """Apply MathWorks help-casing rules (all-lower or Title-only -> UPPER)."""
    if re.fullmatch(r"[a-z]+", name) or re.fullmatch(r"[A-Z][a-z]+", name):
        return name.upper()
    return name


def wrap_help_paragraph(text: str, indent: str = "    ", width: int = 75) -> list[str]:
    """Wrap a help paragraph to MathWorks 75-char width measured from '%'."""
    prefix = "%   "
    max_body = width - len(prefix)
    wrapped = textwrap.wrap(text, width=max_body)
    return [f"{indent}{prefix}{line}" for line in wrapped]


def resolve_python_obj(module_name: str, attr_path: tuple[str, ...]) -> Any:
    mod = importlib.import_module(module_name)
    obj: Any = mod
    for attr in attr_path:
        obj = getattr(obj, attr)
    return obj


def matlab_str(s: str) -> str:
    return '"' + s.replace('"', '""') + '"'


def generate_enum_m(spec: EnumSpec) -> str:
    py_enum = resolve_python_obj(spec.python_module, spec.python_attr_path)
    if not (isinstance(py_enum, type) and issubclass(py_enum, enum.Enum)):
        raise TypeError(f"{spec.python_module}.{'.'.join(spec.python_attr_path)} is not an Enum")

    cls_name = spec.matlab_fqn.split(".")[-1]
    hc_name = help_case(cls_name)
    if len(spec.python_attr_path) == 1:
        attr_array = matlab_str(spec.python_attr_path[0])
    else:
        attr_array = "[" + ", ".join(matlab_str(a) for a in spec.python_attr_path) + "]"

    lines: list[str] = [
        f"classdef {cls_name}",
        f"    %{hc_name} - {spec.summary}",
    ]
    lines.extend(wrap_help_paragraph(spec.description, indent="    "))
    lines.extend(
        [
            "    %",
            f"    %   {hc_name} properties:",
            "    %       Value - Python string value associated with the member",
            "    %",
            f"    %   {hc_name} functions:",
            "    %       to_python   - Convert to the Python enum member",
            f"    %       from_python - Convert a Python enum or text to {hc_name}",
            "    %",
            f"    %   See also {', '.join(spec.see_also)}",
            "",
            "    % AUTO-GENERATED by scripts/generate_matlab_wrappers.py -- DO NOT EDIT.",
            "",
            "    properties (SetAccess = immutable)",
            "        Value (1,1) string % Python string value associated with the member",
            "    end",
            "",
            "    enumeration",
        ]
    )

    max_member_len = max(len(m.name) for m in py_enum)
    for member in py_enum:
        pad = " " * (max_member_len - len(member.name))
        lines.append(f"        {member.name}{pad} ({matlab_str(str(member.value))})")

    lines.extend(
        [
            "    end",
            "",
            "    methods",
            f"        function obj = {cls_name}(val)",
            f"            %{cls_name} - Construct a {cls_name} enumeration member",
            "            obj.Value = val;",
            "        end",
            "",
            "        function pyVal = to_python(obj)",
            "            %to_python - Convert to the corresponding Python enum member",
            "            %   pyVal = to_python(OBJ) returns the Python enum member",
            "            %   corresponding to OBJ.",
            "            arguments",
            f"                obj (1,1) {spec.matlab_fqn}",
            "            end",
            "            pyCls = brimfile.internal.py_module_attr( ...",
            f"                {matlab_str(spec.python_module)}, {attr_array});",
            "            pyVal = py.getattr(pyCls, string(obj));",
            "        end",
            "    end",
            "",
            "    methods (Static)",
            "        function obj = from_python(val)",
            f"            %from_python - Convert a Python enum or text to {hc_name}",
            f"            %   OBJ = from_python(VAL) converts a Python {cls_name} enum,",
            f"            %   MATLAB {cls_name} enum, or text scalar matching a member",
            f"            %   name or value into a {spec.matlab_fqn} member.",
            f"            if isa(val, {matlab_str(spec.matlab_fqn)})",
            "                obj = val;",
            "                return",
            "            end",
            '            if isa(val, "py.enum.Enum")',
            '                key = string(py.getattr(val, "name"));',
            "            elseif ischar(val) || (isstring(val) && isscalar(val))",
            "                key = string(val);",
            "            else",
            '                error("brimfile:InvalidEnumValue", ...',
            f'                    "Cannot convert %s to {spec.matlab_fqn}.", class(val));',
            "            end",
            f"            members = enumeration({matlab_str(spec.matlab_fqn)});",
            "            for k = 1:numel(members)",
            "                if string(members(k)) == key || members(k).Value == key",
            "                    obj = members(k);",
            "                    return",
            "                end",
            "            end",
            "            lowerKey = lower(strtrim(key));",
            "            for k = 1:numel(members)",
            "                if lower(string(members(k))) == lowerKey || ...",
            "                        lower(members(k).Value) == lowerKey",
            "                    obj = members(k);",
            "                    return",
            "                end",
            "            end",
            '            error("brimfile:UnknownEnumValue", ...',
            f'                "Unknown {spec.matlab_fqn} value ''%s''.", key);',
            "        end",
            "    end",
            "end",
            "",
        ]
    )
    return "\n".join(lines)


def generate_physics_files() -> dict[Path, str]:
    import brimfile.physics as bph

    files: dict[Path, str] = {}
    out_dir = PKG_DIR / "+physics"

    # Verify signatures exist in Python
    sig_shift = inspect.signature(bph.Brillouin_shift_water)
    sig_width = inspect.signature(bph.Brillouin_width_water)
    assert list(sig_shift.parameters) == ["wavelength_nm", "temperature_C", "scattering_angle_deg"]
    assert list(sig_width.parameters) == ["wavelength_nm", "temperature_C", "scattering_angle_deg"]

    files[out_dir / "Brillouin_shift_water.m"] = textwrap.dedent(
        """\
        function shift_ghz = Brillouin_shift_water(wavelength_nm, temperature_C, scattering_angle_deg)
        %Brillouin_shift_water - Compute Brillouin frequency shift of water in GHz
        %   shift_ghz = Brillouin_shift_water(wavelength_nm,temperature_C,scattering_angle_deg)
        %   calculates the Brillouin shift of water in GHz for the given laser
        %   wavelength (nm), temperature (degrees Celsius, valid 20 to 40 C), and
        %   scattering angle (degrees).
        %
        %   See also Brillouin_width_water, refractive_index_water

        % AUTO-GENERATED by scripts/generate_matlab_wrappers.py -- DO NOT EDIT.

        arguments
            wavelength_nm (1,1) double {mustBeFinite, mustBePositive, mustBeReal}
            temperature_C (1,1) double {mustBeFinite, mustBeReal}
            scattering_angle_deg (1,1) double {mustBeFinite, mustBeReal}
        end

        pyMod = brimfile.internal.py_module_attr("brimfile.physics");
        shift_ghz = double(pyMod.Brillouin_shift_water( ...
            wavelength_nm, temperature_C, scattering_angle_deg));
        end
        """
    )

    files[out_dir / "Brillouin_width_water.m"] = textwrap.dedent(
        """\
        function width_ghz = Brillouin_width_water(wavelength_nm, temperature_C, scattering_angle_deg)
        %Brillouin_width_water - Compute Brillouin linewidth of water in GHz
        %   width_ghz = Brillouin_width_water(wavelength_nm,temperature_C,scattering_angle_deg)
        %   calculates the Brillouin linewidth of water in GHz for the given laser
        %   wavelength (nm), temperature (degrees Celsius, valid 20 to 40 C), and
        %   scattering angle (degrees).
        %
        %   See also Brillouin_shift_water, refractive_index_water

        % AUTO-GENERATED by scripts/generate_matlab_wrappers.py -- DO NOT EDIT.

        arguments
            wavelength_nm (1,1) double {mustBeFinite, mustBePositive, mustBeReal}
            temperature_C (1,1) double {mustBeFinite, mustBeReal}
            scattering_angle_deg (1,1) double {mustBeFinite, mustBeReal}
        end

        pyMod = brimfile.internal.py_module_attr("brimfile.physics");
        width_ghz = double(pyMod.Brillouin_width_water( ...
            wavelength_nm, temperature_C, scattering_angle_deg));
        end
        """
    )

    n_water = float(bph.refractive_index_water)
    files[out_dir / "refractive_index_water.m"] = textwrap.dedent(
        f"""\
        function n = refractive_index_water()
        %refractive_index_water - Return the refractive index of water constant
        %   N = refractive_index_water() returns the dimensionless refractive index
        %   of water ({n_water}) used by brimfile.physics water models.
        %
        %   See also Brillouin_shift_water, Brillouin_width_water

        % AUTO-GENERATED by scripts/generate_matlab_wrappers.py -- DO NOT EDIT.

        n = {n_water!r};
        end
        """
    )
    return files


def generate_fitting_model_files() -> dict[Path, str]:
    import brimfile.fitting_models as bfm

    files: dict[Path, str] = {}
    out_dir = PKG_DIR / "+fitting_models"

    four_param_models = [
        ("lorentzian", "Evaluate a Lorentzian spectral lineshape", "nu0", "gamma", "a", "b"),
        ("dho", "Evaluate a Damped Harmonic Oscillator spectral lineshape", "nu0", "gamma", "a", "b"),
        ("gaussian", "Evaluate a Gaussian spectral lineshape", "nu0", "gamma", "a", "b"),
    ]

    for fn_name, summary, p1, p2, p3, p4 in four_param_models:
        sig = inspect.signature(getattr(bfm, fn_name))
        assert list(sig.parameters) == ["x", p1, p2, p3, p4]
        hc = help_case(fn_name)
        others = [m[0] for m in four_param_models if m[0] != fn_name] + ["voigt", "get_fit_model"]
        files[out_dir / f"{fn_name}.m"] = textwrap.dedent(
            f"""\
            function y = {fn_name}(x, {p1}, {p2}, {p3}, {p4})
            %{hc} - {summary}
            %   Y = {hc}(X,{help_case(p1)},{help_case(p2)},{help_case(p3)},{help_case(p4)}) evaluates the {fn_name}
            %   lineshape at frequency coordinates X with center {p1}, linewidth
            %   {p2}, peak amplitude {p3}, and baseline offset {p4}.
            %
            %   See also {", ".join(others)}

            % AUTO-GENERATED by scripts/generate_matlab_wrappers.py -- DO NOT EDIT.

            arguments
                x {{mustBeNumeric, mustBeReal}}
                {p1} (1,1) double {{mustBeFinite, mustBeReal}}
                {p2} (1,1) double {{mustBeFinite, mustBeReal}}
                {p3} (1,1) double {{mustBeFinite, mustBeReal}}
                {p4} (1,1) double {{mustBeFinite, mustBeReal}}
            end

            pyMod = brimfile.internal.py_module_attr("brimfile.fitting_models");
            pyX = brimfile.internal.mat2py_array(x);
            y = brimfile.internal.py2mat_value(pyMod.{fn_name}(pyX, {p1}, {p2}, {p3}, {p4}));
            end
            """
        )

    sig_voigt = inspect.signature(bfm.voigt)
    assert list(sig_voigt.parameters) == ["x", "nu0", "gamma_lorentz", "gamma_gauss", "a", "b"]
    files[out_dir / "voigt.m"] = textwrap.dedent(
        """\
        function y = voigt(x, nu0, gamma_lorentz, gamma_gauss, a, b)
        %VOIGT - Evaluate a pseudo-Voigt spectral lineshape
        %   Y = VOIGT(X,nu0,gamma_lorentz,gamma_gauss,A,B) evaluates the
        %   pseudo-Voigt lineshape at frequency coordinates X with center nu0,
        %   Lorentzian FWHM gamma_lorentz, Gaussian FWHM gamma_gauss, peak
        %   amplitude A, and baseline offset B.
        %
        %   See also lorentzian, dho, gaussian, get_fit_model

        % AUTO-GENERATED by scripts/generate_matlab_wrappers.py -- DO NOT EDIT.

        arguments
            x {mustBeNumeric, mustBeReal}
            nu0 (1,1) double {mustBeFinite, mustBeReal}
            gamma_lorentz (1,1) double {mustBeFinite, mustBeReal}
            gamma_gauss (1,1) double {mustBeFinite, mustBeReal}
            a (1,1) double {mustBeFinite, mustBeReal}
            b (1,1) double {mustBeFinite, mustBeReal}
        end

        pyMod = brimfile.internal.py_module_attr("brimfile.fitting_models");
        pyX = brimfile.internal.mat2py_array(x);
        y = brimfile.internal.py2mat_value( ...
            pyMod.voigt(pyX, nu0, gamma_lorentz, gamma_gauss, a, b));
        end
        """
    )

    files[out_dir / "get_fit_model.m"] = textwrap.dedent(
        """\
        function fn = get_fit_model(model)
        %get_fit_model - Return MATLAB function handle for a FitModel enum value
        %   FN = get_fit_model(MODEL) returns the MATLAB function handle
        %   corresponding to MODEL (a brimfile.FitModel member, string, or Python
        %   FitModel enum). Raises an error for unimplemented models such as
        %   FitModel.Undefined or FitModel.Custom.
        %
        %   See also lorentzian, dho, gaussian, voigt, brimfile.FitModel

        % AUTO-GENERATED by scripts/generate_matlab_wrappers.py -- DO NOT EDIT.

        arguments
            model
        end

        modelEnum = brimfile.FitModel.from_python(model);
        switch modelEnum
            case brimfile.FitModel.Lorentzian
                fn = @brimfile.fitting_models.lorentzian;
            case brimfile.FitModel.DHO
                fn = @brimfile.fitting_models.dho;
            case brimfile.FitModel.Gaussian
                fn = @brimfile.fitting_models.gaussian;
            case brimfile.FitModel.Voigt
                fn = @brimfile.fitting_models.voigt;
            otherwise
                error("brimfile:NotImplementedFitModel", ...
                    "Fit model %s is not implemented.", string(modelEnum));
        end
        end
        """
    )
    return files


def generate_metadata_func_files() -> dict[Path, str]:
    import brimfile.metadata.schema as bms

    sig_str = inspect.signature(bms.schema_as_string)
    sig_prt = inspect.signature(bms.print_schema)
    expected = ["include_description", "description_width", "attr_width", "type_width", "mandatory_width"]
    assert list(sig_str.parameters) == expected
    assert list(sig_prt.parameters) == expected

    out_dir = PKG_DIR / "+metadata"
    files: dict[Path, str] = {}

    files[out_dir / "schema_as_string.m"] = textwrap.dedent(
        """\
        function txt = schema_as_string(include_description, options)
        %schema_as_string - Return formatted brim metadata schema as a string
        %   TXT = schema_as_string() formats all brim metadata sections, types,
        %   enum values, mandatory flags, and descriptions as a string scalar.
        %
        %   TXT = schema_as_string(include_description) controls whether the
        %   description column is included (default: true).
        %
        %   TXT = schema_as_string(...,Name=VALUE) specifies formatting widths:
        %       description_width - Column width for descriptions (default: []).
        %       attr_width        - Column width for attribute names (default: 30).
        %       type_width        - Column width for type info (default: []).
        %       mandatory_width   - Column width for mandatory flag (default: 10).
        %
        %   See also print_schema, brimfile.Metadata, brimfile.MetadataType

        % AUTO-GENERATED by scripts/generate_matlab_wrappers.py -- DO NOT EDIT.

        arguments
            include_description (1,1) logical = true
            options.description_width = []
            options.attr_width (1,1) {mustBeNumeric, mustBeInteger, mustBePositive, mustBeReal} = 30
            options.type_width = []
            options.mandatory_width (1,1) {mustBeNumeric, mustBeInteger, mustBePositive, mustBeReal} = 10
        end

        pyMod = brimfile.internal.py_module_attr("brimfile.metadata.schema");

        if isempty(options.description_width)
            descW = py.None;
        else
            descW = py.int(int64(options.description_width));
        end

        if isempty(options.type_width)
            typeW = py.None;
        else
            typeW = py.int(int64(options.type_width));
        end

        txt = string(pyMod.schema_as_string( ...
            include_description, ...
            description_width=descW, ...
            attr_width=py.int(int64(options.attr_width)), ...
            type_width=typeW, ...
            mandatory_width=py.int(int64(options.mandatory_width))));
        end
        """
    )

    files[out_dir / "print_schema.m"] = textwrap.dedent(
        """\
        function print_schema(include_description, options)
        %print_schema - Print the brim metadata schema to the Command Window
        %   print_schema() prints all brim metadata sections, types, allowed enum
        %   values, mandatory flags, and descriptions.
        %
        %   print_schema(include_description) controls whether the description
        %   column is printed (default: true).
        %
        %   print_schema(...,Name=VALUE) specifies formatting widths:
        %       description_width - Column width for descriptions (default: []).
        %       attr_width        - Column width for attribute names (default: 30).
        %       type_width        - Column width for type info (default: []).
        %       mandatory_width   - Column width for mandatory flag (default: 10).
        %
        %   See also schema_as_string, brimfile.Metadata, brimfile.MetadataType

        % AUTO-GENERATED by scripts/generate_matlab_wrappers.py -- DO NOT EDIT.

        arguments
            include_description (1,1) logical = true
            options.description_width = []
            options.attr_width (1,1) {mustBeNumeric, mustBeInteger, mustBePositive, mustBeReal} = 30
            options.type_width = []
            options.mandatory_width (1,1) {mustBeNumeric, mustBeInteger, mustBePositive, mustBeReal} = 10
        end

        txt = brimfile.metadata.schema_as_string( ...
            include_description, ...
            description_width=options.description_width, ...
            attr_width=options.attr_width, ...
            type_width=options.type_width, ...
            mandatory_width=options.mandatory_width);
        fprintf("%s\\n", txt);
        end
        """
    )
    return files


def generate_validation_and_subtypes_files() -> dict[Path, str]:
    import brimfile.subtypes as bst
    import brimfile.validation as bval

    assert list(inspect.signature(bval.validate_json).parameters) == ["json_descriptor"]
    assert list(inspect.signature(bst.get_subtype).parameters) == ["f"]

    files: dict[Path, str] = {}

    files[PKG_DIR / "+validation" / "validate_json.m"] = textwrap.dedent(
        """\
        function errs = validate_json(json_descriptor)
        %validate_json - Validate a brim Zarr hierarchy JSON descriptor string
        %   ERRS = validate_json(json_descriptor) validates a JSON descriptor
        %   string against the brim file specification and returns a row array of
        %   brimfile.ValidationError objects (empty when valid).
        %
        %   See also brimfile.File, brimfile.ValidationError,
        %   brimfile.ValidationLevel, brimfile.ValidationType

        % AUTO-GENERATED by scripts/generate_matlab_wrappers.py -- DO NOT EDIT.

        arguments
            json_descriptor {mustBeTextScalar}
        end

        pyMod = brimfile.internal.py_module_attr("brimfile.validation");
        pyErrs = pyMod.validate_json(string(json_descriptor));
        errs = brimfile.ValidationError.from_python_list(pyErrs);
        end
        """
    )

    files[PKG_DIR / "+subtypes" / "get_subtype.m"] = textwrap.dedent(
        """\
        function st = get_subtype(fileObj)
        %get_subtype - Return the brimfile.SubType declared in a brim file
        %   ST = get_subtype(fileObj) returns the brimfile.SubType of fileObj
        %   (a brimfile.File instance), returning SubType.none if undefined.
        %
        %   See also brimfile.File, brimfile.SubType

        % AUTO-GENERATED by scripts/generate_matlab_wrappers.py -- DO NOT EDIT.

        arguments
            fileObj (1,1) brimfile.File
        end

        st = fileObj.subtype;
        end
        """
    )
    return files


# ---------------------------------------------------------------------------
# MATLAB Introspection -> functionSignatures.json & toolboxSpecification.m
# ---------------------------------------------------------------------------

def _strip_matlab_comments(line: str) -> str:
    """Strip trailing MATLAB % comment while ignoring % inside strings."""
    in_single = False
    in_double = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "%" and not in_single and not in_double:
            return line[:idx]
    return line


def _join_continuations(lines: list[str]) -> list[str]:
    joined: list[str] = []
    buf = ""
    for raw in lines:
        code = _strip_matlab_comments(raw).rstrip()
        if code.endswith("..."):
            buf += code[:-3] + " "
        else:
            buf += code
            joined.append(buf)
            buf = ""
    if buf:
        joined.append(buf)
    return joined


@dataclass
class ParsedArg:
    name: str
    kind: str  # required | optional | namevalue
    types: list[str]
    has_default: bool


@dataclass
class ParsedFunction:
    name: str
    fqn: str
    rel_file: str
    signature: str
    h1: str
    inputs: list[ParsedArg]
    outputs: list[str]
    category: str
    visibility: str


@dataclass
class ParsedClass:
    name: str
    fqn: str
    rel_file: str
    signature: str
    h1: str
    is_enum: bool
    is_handle: bool
    public_methods: list[str]
    static_methods: list[ParsedFunction]
    constructor: ParsedFunction | None
    public_properties: list[str]
    category: str
    visibility: str


def _parse_arg_types(spec: str) -> list[str]:
    """Translate MATLAB arguments-block spec into functionSignatures.json types."""
    types: list[str] = []
    s = spec.strip()
    if not s:
        return types

    # Extract size spec like (1,1), (1,:), (:,1), (:,:)
    size_m = re.search(r"\(([^)]+)\)", s)
    if size_m:
        sz = size_m.group(1).replace(" ", "")
        if sz == "1,1":
            types.append("scalar")
        elif sz == "1,:":
            types.append("row")
        elif sz == ":,1":
            types.append("column")
        elif sz == ":,:":
            types.append("2d")

    # Extract validator braces {...}
    val_m = re.search(r"\{([^}]+)\}", s)
    validators = val_m.group(1) if val_m else ""
    before_brace = s[: val_m.start()] if val_m else s
    before_brace = re.sub(r"\([^)]*\)", "", before_brace).strip()

    # Class token before validators
    if before_brace:
        cls_tok = before_brace.split()[0]
        if cls_tok in {"double", "single", "logical", "string", "char", "struct", "cell", "int32", "int64"}:
            types.append(cls_tok)
        elif cls_tok.startswith("brimfile."):
            types.append(cls_tok)

    if "mustBeTextScalar" in validators:
        if "char" not in types and "string" not in types:
            types.extend(["char", "string"])
        if "scalar" not in types:
            types.append("scalar")
    elif "mustBeNumeric" in validators and not any(t in types for t in ("double", "single", "int32", "int64")):
        types.append("numeric")
    if "mustBeInteger" in validators:
        types.append("integer")
    if "mustBePositive" in validators:
        types.append("positive")
    if "mustBeNonnegative" in validators:
        types.append(">=0")
    if "mustBeReal" in validators:
        types.append("real")
    if "mustBeVector" in validators:
        types.append("vector")

    member_m = re.search(r"mustBeMember\([^,]+,\s*\[([^\]]+)\]\)", validators)
    if member_m:
        raw_choices = re.findall(r'"([^"]+)"|\'([^\']+)\'', member_m.group(1))
        choices = [a or b for a, b in raw_choices]
        if choices:
            quoted = ",".join(f"'{c}'" for c in choices)
            types.append(f"choices={{{quoted}}}")

    # Deduplicate while preserving order
    seen: set[str] = set()
    deduped: list[str] = []
    for t in types:
        if t not in seen:
            seen.add(t)
            deduped.append(t)
    return deduped


def _parse_arguments_block(joined_lines: list[str], start_idx: int) -> list[ParsedArg]:
    args: list[ParsedArg] = []
    idx = start_idx
    while idx < len(joined_lines):
        stripped = joined_lines[idx].strip()
        if stripped == "" or stripped.startswith("%"):
            idx += 1
            continue
        if re.match(r"^arguments\b", stripped):
            is_output = "(Output" in stripped or "(output" in stripped
            idx += 1
            while idx < len(joined_lines):
                entry = joined_lines[idx].strip()
                if re.match(r"^end\b", entry):
                    idx += 1
                    break
                if not is_output and entry and not entry.startswith("%"):
                    # Split default at top-level '='
                    lhs = entry
                    has_default = False
                    depth = 0
                    for i, ch in enumerate(entry):
                        if ch in "({[":
                            depth += 1
                        elif ch in ")}]":
                            depth -= 1
                        elif ch == "=" and depth == 0:
                            lhs = entry[:i].strip()
                            has_default = True
                            break
                    lhs = lhs.rstrip(";").strip()
                    parts = lhs.split(None, 1)
                    if parts:
                        raw_name = parts[0]
                        spec = parts[1] if len(parts) > 1 else ""
                        if raw_name == "~":
                            idx += 1
                            continue
                        if "." in raw_name:
                            nv_name = raw_name.split(".", 1)[1]
                            args.append(
                                ParsedArg(
                                    name=nv_name,
                                    kind="namevalue",
                                    types=_parse_arg_types(spec),
                                    has_default=has_default,
                                )
                            )
                        else:
                            args.append(
                                ParsedArg(
                                    name=raw_name,
                                    kind="ordered" if has_default else "required",
                                    types=_parse_arg_types(spec),
                                    has_default=has_default,
                                )
                            )
                idx += 1
            continue
        break
    return args


def _parse_function_header(header_line: str) -> tuple[list[str], str, list[str]] | None:
    m = re.match(
        r"^\s*function\s+(?:(?:\[(?P<mouts>[^\]]+)\]|(?P<sout>[A-Za-z_]\w*))\s*=\s*)?"
        r"(?P<name>[A-Za-z_][\w.]*)\s*(?:\((?P<ins>[^)]*)\))?",
        header_line,
    )
    if not m:
        return None
    outs: list[str] = []
    if m.group("mouts"):
        outs = [o.strip() for o in m.group("mouts").split(",") if o.strip()]
    elif m.group("sout"):
        outs = [m.group("sout").strip()]
    ins: list[str] = []
    if m.group("ins"):
        ins = [a.strip() for a in m.group("ins").split(",") if a.strip()]
    return outs, m.group("name"), ins


def _extract_h1(raw_lines: list[str], start_idx: int) -> str:
    for line in raw_lines[start_idx : start_idx + 5]:
        s = line.strip()
        if s.startswith("%"):
            text = s.lstrip("%").strip()
            if " - " in text:
                return text.split(" - ", 1)[1].strip()
            parts = text.split(None, 1)
            return parts[1].strip() if len(parts) > 1 else text
        if s:
            break
    return ""


def _fqn_from_path(m_file: Path) -> str:
    rel = m_file.relative_to(TOOLBOX_DIR)
    parts: list[str] = []
    for p in rel.parts[:-1]:
        if p.startswith("+"):
            parts.append(p[1:])
    parts.append(m_file.stem)
    return ".".join(parts)


def _category_from_fqn(fqn: str, is_enum: bool = False) -> str:
    if ".internal." in fqn:
        return "Internal"
    if ".metadata." in fqn:
        return "Metadata"
    if ".physics." in fqn:
        return "Physics"
    if ".fitting_models." in fqn:
        return "Fitting Models"
    if ".subtypes." in fqn:
        return "Subtypes"
    if ".validation." in fqn:
        return "Validation"
    if fqn in {"brimfile.setup", "brimfile.init", "brimfile.version", "brimfile.py2mat"}:
        return "Environment & Utilities"
    if is_enum:
        return "Enumerations"
    return "Core API"


def parse_matlab_file(m_file: Path) -> ParsedFunction | ParsedClass | None:
    raw_lines = m_file.read_text(encoding="utf-8").splitlines()
    joined = _join_continuations(raw_lines)
    fqn = _fqn_from_path(m_file)
    rel_file = m_file.relative_to(TOOLBOX_DIR).as_posix()
    visibility = "internal" if ".internal." in fqn else "public"

    first_code_idx = next((i for i, ln in enumerate(joined) if ln.strip()), None)
    if first_code_idx is None:
        return None
    first_line = joined[first_code_idx].strip()

    if first_line.startswith("function "):
        parsed = _parse_function_header(first_line)
        if not parsed:
            return None
        outs, name, ins = parsed
        h1 = _extract_h1(raw_lines, first_code_idx + 1)
        args = _parse_arguments_block(joined, first_code_idx + 1)
        if not args and ins:
            args = [ParsedArg(a, "required", [], False) for a in ins if a not in {"varargin", "~"}]
        sig = first_line.removeprefix("function ").strip()
        return ParsedFunction(
            name=name,
            fqn=fqn,
            rel_file=rel_file,
            signature=sig,
            h1=h1,
            inputs=args,
            outputs=outs,
            category=_category_from_fqn(fqn),
            visibility=visibility,
        )

    if first_line.startswith("classdef "):
        cls_name = m_file.stem
        h1 = _extract_h1(raw_lines, first_code_idx + 1)
        is_handle = bool(re.search(r"<\s*.*(?:handle|PyWrapper)", first_line))
        is_enum = False
        public_props: list[str] = []
        public_methods: list[str] = []
        static_methods: list[ParsedFunction] = []
        constructor: ParsedFunction | None = None

        # Simple block state machine scanning top-level classdef blocks
        i = first_code_idx + 1
        while i < len(joined):
            s = joined[i].strip()
            if re.match(r"^enumeration\b", s):
                is_enum = True
                i += 1
                while i < len(joined) and not re.match(r"^end\b", joined[i].strip()):
                    i += 1
            elif re.match(r"^properties\b", s):
                is_private = bool(re.search(r"\b(?:Access|GetAccess)\s*=\s*(?:private|protected)", s))
                i += 1
                while i < len(joined) and not re.match(r"^end\b", joined[i].strip()):
                    pline = joined[i].strip()
                    if not is_private and pline:
                        pm = re.match(r"^([A-Za-z_]\w*)\b", pline)
                        if pm:
                            public_props.append(pm.group(1))
                    i += 1
            elif re.match(r"^methods\b", s):
                is_private = bool(re.search(r"\bAccess\s*=\s*(?:private|protected)", s))
                is_static = bool(re.search(r"\bStatic\b", s))
                i += 1
                depth = 1
                while i < len(joined) and depth > 0:
                    mline = joined[i].strip()
                    if re.match(r"^(?:function|if|for|while|switch|try|parfor|arguments)\b", mline):
                        if mline.startswith("function ") and depth == 1 and not is_private:
                            parsed = _parse_function_header(mline)
                            if parsed:
                                outs, mname, mins = parsed
                                if not mname.startswith("get.") and not mname.startswith("set."):
                                    margs = _parse_arguments_block(joined, i + 1)
                                    # Drop leading obj parameter for instance methods
                                    if not is_static and mname != cls_name:
                                        if margs and margs[0].name == "obj":
                                            margs = margs[1:]
                                    mh1 = _extract_h1(raw_lines, i + 1)
                                    msig = mline.removeprefix("function ").strip()
                                    pf = ParsedFunction(
                                        name=mname,
                                        fqn=f"{fqn}.{mname}",
                                        rel_file=rel_file,
                                        signature=msig,
                                        h1=mh1,
                                        inputs=margs,
                                        outputs=outs,
                                        category=_category_from_fqn(fqn, is_enum=is_enum),
                                        visibility=visibility,
                                    )
                                    if mname == cls_name:
                                        constructor = pf
                                    else:
                                        if mname != "delete":
                                            public_methods.append(mname)
                                        if is_static:
                                            static_methods.append(pf)
                        depth += 1
                    elif re.match(r"^end\b", mline):
                        depth -= 1
                    i += 1
                continue
            i += 1

        ctor_sig = constructor.signature if constructor else f"obj = {cls_name}()"
        return ParsedClass(
            name=cls_name,
            fqn=fqn,
            rel_file=rel_file,
            signature=ctor_sig,
            h1=h1,
            is_enum=is_enum,
            is_handle=is_handle,
            public_methods=public_methods,
            static_methods=static_methods,
            constructor=constructor,
            public_properties=public_props,
            category=_category_from_fqn(fqn, is_enum=is_enum),
            visibility=visibility,
        )

    return None


def _discover_matlab_symbols() -> tuple[list[ParsedFunction], list[ParsedClass]]:
    funcs: list[ParsedFunction] = []
    classes: list[ParsedClass] = []
    for m_file in sorted(PKG_DIR.rglob("*.m")):
        parsed = parse_matlab_file(m_file)
        if isinstance(parsed, ParsedFunction):
            funcs.append(parsed)
        elif isinstance(parsed, ParsedClass):
            classes.append(parsed)
    return funcs, classes


def _sig_entry_from_parsed(pf: ParsedFunction) -> dict[str, Any]:
    inputs_json: list[dict[str, Any]] = []
    for arg in pf.inputs:
        item: dict[str, Any] = {"name": arg.name, "kind": arg.kind}
        # Only include valid functionSignatures type tokens
        if arg.types:
            item["type"] = arg.types
        inputs_json.append(item)
    entry: dict[str, Any] = {}
    if inputs_json:
        entry["inputs"] = inputs_json
    if pf.outputs:
        entry["outputs"] = [{"name": o} for o in pf.outputs]
    return entry


def generate_function_signatures_json(
    funcs: list[ParsedFunction], classes: list[ParsedClass]
) -> str:
    """Emit MATLAB toolbox/resources/functionSignatures.json per MathWorks schema."""
    doc: dict[str, Any] = {"_schemaVersion": "1.0.0"}

    for fn in funcs:
        if fn.visibility != "public":
            continue
        entry = _sig_entry_from_parsed(fn)
        if entry:
            doc[fn.fqn] = entry

    for cls in classes:
        if cls.visibility != "public":
            continue
        if cls.constructor and not cls.is_enum:
            entry = _sig_entry_from_parsed(cls.constructor)
            if entry:
                doc[cls.fqn] = entry
        for sm in cls.static_methods:
            entry = _sig_entry_from_parsed(sm)
            if entry:
                doc[sm.fqn] = entry

    return json.dumps(doc, indent=2) + "\n"


def _read_project_toolbox_version() -> str:
    """Read the deterministic toolbox version from MATLAB project metadata."""
    proj_root = MATLAB_ROOT / "resources" / "project" / "root"
    if proj_root.exists():
        for xml_file in sorted(proj_root.glob("*.xml")):
            text = xml_file.read_text(encoding="utf-8", errors="ignore")
            m = re.search(r"&quot;toolboxVersion&quot;:&quot;(\d+\.\d+\.\d+)&quot;", text)
            if m:
                return m.group(1)
    return "0.1.0"


def generate_toolbox_specification_m(
    funcs: list[ParsedFunction], classes: list[ParsedClass]
) -> str:
    """Emit buildUtilities/toolboxSpecification.m matching MathWorks template."""
    tbx_ver = _read_project_toolbox_version()

    lines: list[str] = [
        "function spec = toolboxSpecification()",
        "%toolboxSpecification - Interface specification for the brimfile toolbox",
        "%   SPEC = toolboxSpecification() returns the brimfile MATLAB toolbox",
        "%   public API and internal support specification as a struct.",
        "",
        "% AUTO-GENERATED by scripts/generate_matlab_wrappers.py -- DO NOT EDIT.",
        "",
        '    spec.toolbox.name = "brimfile";',
        f"    spec.toolbox.version = {matlab_str(tbx_ver)};",
        '    spec.toolbox.summary = "MATLAB wrapper for reading and writing Brillouin imaging (brim) files.";',
        '    spec.toolbox.purpose = "Wrap the full public-facing Python brimfile API for MATLAB R2023b+.";',
        '    spec.toolbox.sourcePath = "toolbox";',
        "",
        "    spec.entries = { ...",
    ]

    for fn in funcs:
        lines.append(
            f'        struct("function", {matlab_str(fn.fqn)}, "file", {matlab_str(fn.rel_file)}, ...'
        )
        lines.append(
            f'               "signature", {matlab_str(fn.signature)}, "h1", {matlab_str(fn.h1)}, ...'
        )
        lines.append(
            f'               "category", {matlab_str(fn.category)}, "visibility", {matlab_str(fn.visibility)}, ...'
        )
        lines.append('               "type", "function"); ...')

    for cls in classes:
        methods_cell = "{{" + ", ".join(matlab_str(m) for m in cls.public_methods) + "}}"
        props_cell = "{{" + ", ".join(matlab_str(p) for p in cls.public_properties) + "}}"
        lines.append(
            f'        struct("function", {matlab_str(cls.fqn)}, "file", {matlab_str(cls.rel_file)}, ...'
        )
        lines.append(
            f'               "signature", {matlab_str(cls.signature)}, "h1", {matlab_str(cls.h1)}, ...'
        )
        lines.append(
            f'               "category", {matlab_str(cls.category)}, "visibility", {matlab_str(cls.visibility)}, ...'
        )
        lines.append(
            f'               "type", "classdef", "methods", {methods_cell}, "properties", {props_cell}); ...'
        )

    lines.extend(["    };", "end", ""])
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Python <-> MATLAB Public API Parity Audit
# ---------------------------------------------------------------------------

# Intentionally excluded Python symbols (with rationale):
# - *_async methods: MATLAB wrapper is synchronous.
# - Data.get_PSD: deprecated in Python (use get_PSD_as_spatial_map).
# - Data.list_data_groups: low-level static helper accepting FileAbstraction;
#   users call File.list_data_groups().
# - Metadata.add_v0_1 / add_v0_2: version-specific dispatch targets behind Metadata.add().
# - Compression.to_zarr_compressor: internal Zarr backend helper.
# - brimfile.converter: experimental optional h5py converter, excluded per user spec.
EXCLUDED_CLASS_MEMBERS: dict[str, set[str]] = {
    "Data": {"get_PSD", "list_data_groups", "from_existing_async"},
    "Metadata": {"add_v0_1", "add_v0_2"},
    "Compression": {"to_zarr_compressor"},
}

# Python -> MATLAB member name mapping where MATLAB cannot use Python dunder syntax
RENAMED_CLASS_MEMBERS: dict[tuple[str, str], str] = {
    ("Metadata", "__getitem__"): "get",
}


def check_api_parity(
    funcs: list[ParsedFunction], classes: list[ParsedClass]
) -> list[str]:
    """Verify every public Python brimfile class/method/property/enum/function is wrapped."""
    import brimfile
    import brimfile.file_abstraction as bfa
    import brimfile.fitting_models as bfm
    import brimfile.metadata as bmd
    import brimfile.physics as bph
    import brimfile.subtypes as bst
    import brimfile.subtypes.single_point_VIPA as bvipa
    import brimfile.validation as bval

    errors: list[str] = []
    cls_by_fqn = {c.fqn: c for c in classes}
    fn_by_fqn = {f.fqn: f for f in funcs}

    # 1. Check all 16 Enums and every member name & value
    for espec in ENUM_SPECS:
        py_enum = resolve_python_obj(espec.python_module, espec.python_attr_path)
        m_cls = cls_by_fqn.get(espec.matlab_fqn)
        if m_cls is None:
            errors.append(f"Missing MATLAB enum class: {espec.matlab_fqn}")
            continue
        m_text = (PKG_DIR / espec.matlab_rel_path).read_text(encoding="utf-8")
        for member in py_enum:
            if not re.search(rf"^\s+{re.escape(member.name)}\s+\(", m_text, re.MULTILINE):
                errors.append(f"Missing enum member {espec.matlab_fqn}.{member.name}")

    # 2. Check core classes and every public sync method & property
    class_map: list[tuple[type[Any], str]] = [
        (brimfile.File, "brimfile.File"),
        (brimfile.Data, "brimfile.Data"),
        (brimfile.AnalysisResults, "brimfile.AnalysisResults"),
        (brimfile.Metadata, "brimfile.Metadata"),
        (brimfile.metadata.types.MetadataItem, "brimfile.MetadataItem"),
        (brimfile.Calibration, "brimfile.Calibration"),
        (bfa.FileAbstraction.Compression, "brimfile.Compression"),
        (bval.ValidationError, "brimfile.ValidationError"),
    ]

    for py_cls, m_fqn in class_map:
        m_cls = cls_by_fqn.get(m_fqn)
        if m_cls is None:
            errors.append(f"Missing MATLAB class: {m_fqn}")
            continue
        m_methods = set(m_cls.public_methods)
        m_props = set(m_cls.public_properties)
        excluded = EXCLUDED_CLASS_MEMBERS.get(py_cls.__name__, set())

        for attr_name, obj in py_cls.__dict__.items():
            if attr_name in excluded:
                continue
            if attr_name.startswith("_") and attr_name != "__getitem__":
                continue
            if isinstance(obj, type):
                # Nested enum/class aliases (Quantity, PeakType, FitModel, Item, Type, AnalysisResults)
                continue
            if isinstance(obj, (staticmethod, classmethod)):
                fn = obj.__func__
                if inspect.iscoroutinefunction(fn):
                    continue
                target = RENAMED_CLASS_MEMBERS.get((py_cls.__name__, attr_name), attr_name)
                if target not in m_methods:
                    errors.append(f"Missing MATLAB method {m_fqn}.{target} (Python {py_cls.__name__}.{attr_name})")
            elif isinstance(obj, property):
                if attr_name not in m_props:
                    errors.append(f"Missing MATLAB property {m_fqn}.{attr_name}")
            elif callable(obj):
                if inspect.iscoroutinefunction(obj):
                    continue
                target = RENAMED_CLASS_MEMBERS.get((py_cls.__name__, attr_name), attr_name)
                if target not in m_methods:
                    errors.append(f"Missing MATLAB method {m_fqn}.{target} (Python {py_cls.__name__}.{attr_name})")
            elif isinstance(obj, (int, float, str)):
                if attr_name not in m_props:
                    errors.append(f"Missing MATLAB constant/property {m_fqn}.{attr_name}")

        # Dataclass fields (e.g. ValidationError)
        if hasattr(py_cls, "__dataclass_fields__"):
            for fname in py_cls.__dataclass_fields__:
                if fname not in m_props:
                    errors.append(f"Missing MATLAB property {m_fqn}.{fname}")

    # 3. Check public submodule functions
    module_map: list[tuple[Any, str]] = [
        (bmd.schema, "brimfile.metadata"),
        (bfm, "brimfile.fitting_models"),
        (bph, "brimfile.physics"),
        (bst, "brimfile.subtypes"),
        (bvipa, "brimfile.subtypes.single_point_VIPA"),
        (bval, "brimfile.validation"),
    ]
    for mod, m_prefix in module_map:
        for fn_name, fn in inspect.getmembers(mod, inspect.isfunction):
            if fn.__module__ != mod.__name__:
                continue
            if fn_name.startswith("_") or inspect.iscoroutinefunction(fn):
                continue
            expected_fqn = f"{m_prefix}.{fn_name}"
            if expected_fqn not in fn_by_fqn:
                errors.append(f"Missing MATLAB function: {expected_fqn}")

    # Check physics constant & package version
    for extra in ("brimfile.version", "brimfile.physics.refractive_index_water"):
        if extra not in fn_by_fqn:
            errors.append(f"Missing MATLAB function: {extra}")

    return errors


def collect_generated_files() -> dict[Path, str]:
    generated: dict[Path, str] = {}
    for spec in ENUM_SPECS:
        generated[PKG_DIR / spec.matlab_rel_path] = generate_enum_m(spec)
    generated.update(generate_physics_files())
    generated.update(generate_fitting_model_files())
    generated.update(generate_metadata_func_files())
    generated.update(generate_validation_and_subtypes_files())
    return generated


def write_or_check(files: dict[Path, str], *, check: bool) -> list[str]:
    drifts: list[str] = []
    for path, content in sorted(files.items()):
        if check:
            if not path.exists():
                drifts.append(f"Missing generated file: {path.relative_to(REPO_ROOT)}")
            else:
                existing = path.read_text(encoding="utf-8")
                if existing != content:
                    drifts.append(f"Out-of-date generated file: {path.relative_to(REPO_ROOT)}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
    return drifts


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate and audit brimfile MATLAB wrappers.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify generated files are up to date and MATLAB API matches Python brimfile.",
    )
    parser.add_argument(
        "--skip-parity",
        action="store_true",
        help="Skip Python-to-MATLAB parity check (useful during initial bootstrapping).",
    )
    args = parser.parse_args()

    # Step 1: Generate/check MATLAB enum & submodule wrapper .m files
    gen_m_files = collect_generated_files()
    drifts = write_or_check(gen_m_files, check=args.check)

    # Step 2: Introspect all MATLAB files (generated + hand-written) for metadata artifacts
    funcs, classes = _discover_matlab_symbols()
    meta_files: dict[Path, str] = {
        FUNC_SIGS_PATH: generate_function_signatures_json(funcs, classes),
        SPEC_PATH: generate_toolbox_specification_m(funcs, classes),
    }
    drifts.extend(write_or_check(meta_files, check=args.check))

    # Step 3: API parity check
    parity_errors: list[str] = []
    if not args.skip_parity:
        parity_errors = check_api_parity(funcs, classes)

    if args.check:
        if drifts:
            print("Generated file drift detected:")
            for d in drifts:
                print(f"  - {d}")
        if parity_errors:
            print("Python <-> MATLAB API parity errors:")
            for e in parity_errors:
                print(f"  - {e}")
        if drifts or parity_errors:
            print("\nRun `python scripts/generate_matlab_wrappers.py` to regenerate.")
            return 1
        print(
            f"OK: {len(gen_m_files)} generated MATLAB files, functionSignatures.json, "
            f"toolboxSpecification.m, and full Python API parity verified."
        )
        return 0

    print(
        f"Generated {len(gen_m_files)} MATLAB files + functionSignatures.json + toolboxSpecification.m."
    )
    if parity_errors:
        print(f"Notice: {len(parity_errors)} remaining parity items:")
        for e in parity_errors:
            print(f"  - {e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
