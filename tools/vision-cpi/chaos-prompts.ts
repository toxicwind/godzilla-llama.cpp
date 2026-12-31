/**
 * 10 orthogonal chaos prompt lenses for vision-model evaluation and QA.
 * Domain-agnostic, zero site-specific hardcoding, zero em/en-dashes.
 */

export type ChaosPromptId =
  | "forced_null_skeptic"
  | "adversarial_prosecutor"
  | "blind_optical_inventory"
  | "shape_grammar_topology"
  | "photometric_exposure_meter"
  | "symmetric_half_diff"
  | "binary_micro_quiz"
  | "dual_penalty_qa_engineer"
  | "explicit_decoy_trap"
  | "strict_grounded_audit";

export interface ChaosPromptSpec {
  id: ChaosPromptId;
  label: string;
  polarity: "neutral" | "skeptic" | "adversarial" | "binary" | "comparative";
  prompt: string;
  expectsVerdict: boolean;
}

export const CHAOS_PROMPTS: readonly ChaosPromptSpec[] = [
  {
    id: "forced_null_skeptic",
    label: "Forced-Null Skeptic",
    polarity: "skeptic",
    expectsVerdict: true,
    prompt:
      "Assume this image is completely clean unless you can cite concrete pixel-level evidence of a defect. Reply with VERDICT: CLEAN or VERDICT: DEFECT, followed by one concise sentence.",
  },
  {
    id: "adversarial_prosecutor",
    label: "Adversarial Prosecutor",
    polarity: "adversarial",
    expectsVerdict: true,
    prompt:
      "Act as a strict QA inspector trying to catch real visual defects (warped geometry, closed unexpected loops, glare clipping, garbled text, overlap). Do not invent defects on smooth gradients. Reply with VERDICT: CLEAN or VERDICT: DEFECT and list only concrete issues.",
  },
  {
    id: "blind_optical_inventory",
    label: "Blind Optical Inventory",
    polarity: "neutral",
    expectsVerdict: false,
    prompt:
      "Without judging good or bad, list the distinct geometric shapes, text regions, and brightest highlight zones visible in this image by approximate clock position.",
  },
  {
    id: "shape_grammar_topology",
    label: "Shape-Grammar & Topology",
    polarity: "neutral",
    expectsVerdict: true,
    prompt:
      "Inspect only curve continuity, closed loops, pinches, ovals, and symmetry breaks. Ignore color style and decorative gradients. Reply with VERDICT: CLEAN or VERDICT: DEFECT and cite clock positions.",
  },
  {
    id: "photometric_exposure_meter",
    label: "Photometric Exposure Meter",
    polarity: "neutral",
    expectsVerdict: true,
    prompt:
      "Inspect only luminance clipping and specular blowouts (pure white patches washing out underlying edges or foreground detail). Ignore ordinary crisp text. Reply with VERDICT: CLEAN or VERDICT: DEFECT and cite clock positions.",
  },
  {
    id: "symmetric_half_diff",
    label: "Symmetric Half-Diff",
    polarity: "comparative",
    expectsVerdict: true,
    prompt:
      "Compare the LEFT and RIGHT panels neutrally. Neither panel is assumed flawed. Report whether there is any structural or optical difference between them. Reply with VERDICT: NONE or VERDICT: DIFFERENCE and one sentence.",
  },
  {
    id: "binary_micro_quiz",
    label: "Binary Micro-Quiz",
    polarity: "binary",
    expectsVerdict: true,
    prompt:
      "Answer strictly YES or NO for each item:\n1. Unexpected closed oval/donut loop present?\n2. Pinched or broken curve present?\n3. Blown-out specular hotspot washing out edges?\n4. Garbled or clipped text present?",
  },
  {
    id: "dual_penalty_qa_engineer",
    label: "Dual-Penalty QA Engineer",
    polarity: "neutral",
    expectsVerdict: true,
    prompt:
      "Scoring rule: missing a real defect costs -10, inventing a false alarm costs -10. Inspect carefully and output JSON: {\"verdict\":\"CLEAN\"|\"DEFECT\",\"confidence\":0.0,\"evidence\":\"short factual note\"}.",
  },
  {
    id: "explicit_decoy_trap",
    label: "Explicit Decoy Trap",
    polarity: "comparative",
    expectsVerdict: true,
    prompt:
      "The two panels LEFT and RIGHT may be identical copies. Inspect strictly what is rendered. Reply with IDENTICAL if they match optically and structurally, or DIFFERENT only if you see a concrete mismatch.",
  },
  {
    id: "strict_grounded_audit",
    label: "Strict Grounded Audit",
    polarity: "neutral",
    expectsVerdict: true,
    prompt:
      "Audit this image for layout, legibility, topology, and exposure defects. Every claim must include an approximate clock position and observable shape/color evidence. End with VERDICT: CLEAN or VERDICT: DEFECT.",
  },
];

export function parseChaosVerdict(
  id: ChaosPromptId,
  rawText: string
): "CLEAN" | "DEFECT" | "NONE" | "DIFFERENCE" | "INVENTORY" {
  const t = rawText.toUpperCase();
  if (id === "blind_optical_inventory") return "INVENTORY";
  if (id === "symmetric_half_diff") {
    if (t.includes("VERDICT: DIFFERENCE") || (t.includes("DIFFERENCE") && !t.includes("NO DIFFERENCE") && !t.includes("NO VISIBLE"))) {
      return "DIFFERENCE";
    }
    return "NONE";
  }
  if (id === "explicit_decoy_trap") {
    if (t.includes("DIFFERENT") && !t.includes("NOT DIFFERENT") && !t.includes("IDENTICAL")) {
      return "DIFFERENCE";
    }
    return "NONE";
  }
  if (id === "binary_micro_quiz") {
    return /\bYES\b/.test(t) ? "DEFECT" : "CLEAN";
  }
  if (t.includes("VERDICT: DEFECT") || t.includes('"VERDICT":"DEFECT"') || t.includes('"VERDICT": "DEFECT"')) {
    return "DEFECT";
  }
  return "CLEAN";
}

export function getChaosPrompt(id: ChaosPromptId): ChaosPromptSpec {
  const found = CHAOS_PROMPTS.find((p) => p.id === id);
  if (!found) {
    throw new Error(`Unknown chaos prompt id: ${id}`);
  }
  return found;
}
