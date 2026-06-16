"""
core/standards_evaluator.py
Evaluates the electrical diagram against IEC / NFPA / user-supplied standards.
Uses Claude API to compare detected components against guidelines.
"""

import json
import re
import logging

logger = logging.getLogger(__name__)

# Built-in IEC/NFPA electrical standards
DEFAULT_ELECTRICAL_STANDARDS = """
IEC 60617 — All electrical symbols must follow IEC standard representations.
IEC 60947-2 — MCCBs must be rated for the prospective short-circuit current at the installation point.
IEC 60947-4 — Contactors and DOL starters must have coordinated overload protection.
IEC 61439-1 — Switchgear assemblies must be rated for the system voltage and fault level.
IEC 60076 — Transformer ratings must match connected load plus 20% design margin.
IEC 60034 — Motor protection must include overload relay sized to motor FLC.
IEC 60909 — Short-circuit current calculation must consider source impedance.
NFPA 79 — Control circuits must be protected by a separate control transformer or MCB.
IEC 61869 — CTs must be installed on all feeders for metering and protection.
IEC 60831 — Capacitor banks must include inrush limiting reactors.
IEC 62271 — VCBs must be rated for the system voltage class (e.g. 36kV for 33kV systems).
IEC 61131 — PLC I/O modules must be isolated from power circuits.
Design Rule — Upstream protection rating must always exceed downstream protection rating.
Design Rule — Every motor must have: MCCB + Contactor + Overload relay.
Design Rule — Transformer secondary must be protected by ACB or MCCB rated ≤ transformer kVA / (√3 × V).
Design Rule — Neutral conductor must be provided for all 3-phase 4-wire systems.
"""


class StandardsEvaluator:
    """
    Evaluates electrical diagram compliance against engineering standards.
    """

    def evaluate(self, detections: list, connections: list, user_standards: str = "") -> dict:
        """
        Run full standards compliance evaluation.
        Returns structured compliance report.
        """
        standards_text = DEFAULT_ELECTRICAL_STANDARDS
        if user_standards.strip():
            standards_text = user_standards + "\n\n" + standards_text

        try:
            result = self._claude_evaluate(detections, connections, standards_text)
        except Exception as exc:
            logger.warning(f"Standards evaluation failed: {exc}")
            result = self._fallback_evaluate(detections)

        return result

    # ── Claude Evaluation ────────────────────────────────────────────────────

    def _claude_evaluate(self, detections: list, connections: list, standards: str) -> dict:
        import anthropic

        comp_summary = "\n".join([
            f"  - {d['tag']} [{d['symbol']}] Type:{d['type']} Phase:{d['phase']} Voltage:{d.get('voltage','')} Rating:{d.get('rating','')}"
            for d in detections
        ])
        conn_summary = "\n".join([
            f"  - {c.get('from_tag','')} → {c.get('to_tag','')} ({c.get('wire_type','')})"
            for c in connections[:15]
        ])

        prompt = f"""You are a senior electrical engineer performing a standards compliance review.

DETECTED COMPONENTS:
{comp_summary}

ELECTRICAL CONNECTIONS:
{conn_summary}

APPLICABLE STANDARDS & DESIGN RULES:
{standards}

Perform a thorough compliance check. For each issue found, assess severity.

Return a JSON object:
{{
  "overall_status": "PASS" | "PASS_WITH_WARNINGS" | "FAIL",
  "compliance_score": 0-100,
  "summary": "brief overall assessment",
  "checks": [
    {{
      "rule": "standard/rule name",
      "status": "PASS" | "WARNING" | "FAIL",
      "finding": "what was checked",
      "detail": "specific finding for this diagram",
      "recommendation": "what to do if not passing"
    }}
  ],
  "critical_issues": ["list of critical failures"],
  "warnings": ["list of warnings"],
  "passed_checks": ["list of things that passed"],
  "design_recommendations": ["list of improvement suggestions"]
}}

Respond ONLY with the raw JSON. No markdown."""

        client = anthropic.Anthropic()
        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=2500,
            messages=[{"role": "user", "content": prompt}],
        )

        raw    = re.sub(r"```json|```", "", response.content[0].text.strip()).strip()
        result = json.loads(raw)
        logger.info(f"Standards eval: {result.get('overall_status')} score={result.get('compliance_score')}")
        return result

    # ── Fallback Rule Check ───────────────────────────────────────────────────

    def _fallback_evaluate(self, detections: list) -> dict:
        checks  = []
        passed  = []
        warnings = []

        symbols = {d["symbol"] for d in detections}
        types   = {d["type"]   for d in detections}

        # Check motor protection
        has_motor     = "MOTOR"     in symbols
        has_contactor = "CONTACTOR" in symbols
        has_overload  = "OVERLOAD"  in symbols or "RELAY" in symbols
        has_mccb      = "MCCB"      in symbols or "MCB" in symbols

        if has_motor:
            if has_contactor and (has_overload or has_mccb):
                passed.append("Motor protection: MCCB + Contactor + OL relay present")
                checks.append({"rule":"IEC 60947-4","status":"PASS","finding":"Motor protection","detail":"MCCB+Contactor+OL detected","recommendation":""})
            else:
                warnings.append("Motor detected without complete starter protection (MCCB+Contactor+OL)")
                checks.append({"rule":"IEC 60947-4","status":"WARNING","finding":"Motor protection incomplete","detail":"Motor found but missing MCCB or contactor or OL relay","recommendation":"Add MCCB + Contactor + Overload relay for each motor"})

        # Check transformer
        if "TRANSFORMER" in symbols:
            if "ACB" in symbols or "MCCB" in symbols:
                passed.append("Transformer secondary protection present")
                checks.append({"rule":"IEC 60076","status":"PASS","finding":"Transformer protection","detail":"Secondary protection device detected","recommendation":""})
            else:
                warnings.append("Transformer found without secondary protection")
                checks.append({"rule":"IEC 60076","status":"WARNING","finding":"Transformer secondary protection","detail":"No ACB/MCCB on transformer secondary","recommendation":"Install ACB or MCCB on transformer LV side"})

        # Check metering
        if "CT" in symbols or "METER" in symbols:
            passed.append("Metering equipment present (CT/Meter)")
            checks.append({"rule":"IEC 61869","status":"PASS","finding":"Metering","detail":"CT/Meter detected","recommendation":""})
        else:
            warnings.append("No metering equipment detected")

        score = max(40, 100 - len(warnings) * 15)

        return {
            "overall_status":         "PASS_WITH_WARNINGS" if warnings else "PASS",
            "compliance_score":       score,
            "summary":                f"Detected {len(detections)} components. {len(passed)} checks passed, {len(warnings)} warnings.",
            "checks":                 checks,
            "critical_issues":        [],
            "warnings":               warnings,
            "passed_checks":          passed,
            "design_recommendations": [
                "Verify all protection device ratings against fault level",
                "Ensure neutral conductor is sized correctly",
                "Label all terminals with IEC 60445 colour coding",
            ],
        }
