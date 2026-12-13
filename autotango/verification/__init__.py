"""Pillar 3: Verification Feedback (Contract Compiler, S0->S3 Gates, MsprofCausalMicroscope)."""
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
from autotango.verification.microscope import (
    BOTTLENECK_TYPES,
    CaseDiagnosis,
    MicroscopeDiagnosis,
    MsprofCausalMicroscope,
    RegimeSummary,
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
]
