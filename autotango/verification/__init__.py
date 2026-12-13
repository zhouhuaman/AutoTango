"""Pillar 3: Dual-Loop Verification (Pre-Board Compile/Accuracy/CostModel & On-Board msprof Parser)."""
from __future__ import annotations

from autotango.verification.contract import (
    AdversarialProbe,
    OperatorContract,
    StageGateSpec,
    VerificationSuite,
    build_verification_suite,
    infer_operator_archetype,
    parse_operator_contract,
    run_local_s3_adversarial_harness,
)
from autotango.verification.cost_model import (
    AscendAnalyticalCostModel,
    CaseCostEstimate,
    CostModelEvaluation,
    WorkloadCase,
    default_workloads_for_archetype,
)
from autotango.verification.microscope import (
    BOTTLENECK_TYPES,
    CaseDiagnosis,
    MicroscopeDiagnosis,
    MsprofCausalMicroscope,
    RegimeSummary,
)
from autotango.verification.msprof_parser import (
    MsprofDiagnosisReport,
    MsprofReportParser,
)
from autotango.verification.preboard import (
    PreBoardAccuracyReport,
    PreBoardAccuracyVerifier,
    PreBoardCompileReport,
    PreBoardCompileVerifier,
    simulate_bf16,
    simulate_fp16,
)

__all__ = [
    "AdversarialProbe",
    "OperatorContract",
    "StageGateSpec",
    "VerificationSuite",
    "build_verification_suite",
    "infer_operator_archetype",
    "parse_operator_contract",
    "run_local_s3_adversarial_harness",
    "BOTTLENECK_TYPES",
    "CaseDiagnosis",
    "RegimeSummary",
    "MicroscopeDiagnosis",
    "MsprofCausalMicroscope",
    "PreBoardCompileReport",
    "PreBoardCompileVerifier",
    "PreBoardAccuracyReport",
    "PreBoardAccuracyVerifier",
    "simulate_fp16",
    "simulate_bf16",
    "WorkloadCase",
    "CaseCostEstimate",
    "CostModelEvaluation",
    "AscendAnalyticalCostModel",
    "default_workloads_for_archetype",
    "MsprofDiagnosisReport",
    "MsprofReportParser",
]
