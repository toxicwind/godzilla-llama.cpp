/**
 * Composable, domain-agnostic visual QA lenses and tolerant structured parser.
 * Zero site-specific or shape-specific hardcoding.
 */
import type { Box, DefectFinding, DefectType, LensName, Severity } from "./schema.ts";

const LENS_RULES: Record<LensName, string> = {
  geometry:
    "Check for malformed or unexpected shapes, warped or broken curves, closed oval/donut/ring loops inside a regular pattern, or mismatched geometry.",
  glare:
    "Check for blown-out white or clipped specular glare hotspots washing out edges, borders, seams, or foreground detail.",
  ui_layout:
    "Check for clipping, element overlap, truncation, off-center alignment, broken borders, or spacing collisions.",
  ocr:
    "Check visible text (including small labels or non-Latin scripts) for garbling, clipping, truncation, low contrast, or illegibility.",
  slate:
    "Check for blank frames, solid-color slates, frozen/corrupted blocks, or missing content panels.",
  focus: "Evaluate the caller's custom focus instruction below carefully.",
};

export function composeLensPrompt(
  tileId: string,
  clock: string,
  lenses: LensName[],
  focus?: string
): string {
  const checks = lenses
    .map((l) => `- [${l}] ${LENS_RULES[l]}`)
    .join("\n");
  const focusBlock = focus ? `\nCaller focus: ${focus}` : "";
  return [
    `Inspect tile "${tileId}" (approx frame position: ${clock}) for real-world visual defects.`,
    checks,
    focusBlock,
    "Reply with STRICT JSON only:",
    '{"status":"DEFECT"|"CLEAN","findings":[{"type":"geometry_anomaly|clipping_overlap|truncation|glare_exposure|contrast_legibility|ocr_text|alignment|slate_blank|custom_focus","severity":"low|medium|high","confidence":0.0,"clock":"' +
      clock +
      '","evidence":"concise factual observation"}]}',
    "If genuinely clean with no real defect, return {\"status\":\"CLEAN\",\"findings\":[]}. Do not invent defects on smooth gradients.",
  ]
    .filter(Boolean)
    .join("\n");
}

function normalizeType(raw: string): DefectType {
  const s = raw.toLowerCase();
  if (s.includes("glare") || s.includes("exposure") || s.includes("white") || s.includes("blown")) {
    return "glare_exposure";
  }
  if (s.includes("ocr") || s.includes("text") || s.includes("garbl") || s.includes("font")) {
    return "ocr_text";
  }
  if (s.includes("trunc")) return "truncation";
  if (s.includes("clip") || s.includes("overlap") || s.includes("collid")) return "clipping_overlap";
  if (s.includes("align") || s.includes("center") || s.includes("offset")) return "alignment";
  if (s.includes("contrast") || s.includes("legib")) return "contrast_legibility";
  if (s.includes("slate") || s.includes("blank") || s.includes("freeze")) return "slate_blank";
  if (s.includes("focus") || s.includes("custom")) return "custom_focus";
  return "geometry_anomaly";
}

function normalizeSeverity(raw: string): Severity {
  const s = raw.toLowerCase();
  if (s.includes("high") || s.includes("crit") || s.includes("sev")) return "high";
  if (s.includes("low") || s.includes("min")) return "low";
  return "medium";
}

export function parseLensOutput(
  text: string,
  tileId: string,
  bbox: Box,
  defaultClock: string
): { status: "DEFECT" | "CLEAN"; findings: DefectFinding[] } {
  const trimmed = text.trim();
  if (!trimmed) return { status: "CLEAN", findings: [] };

  // Try strict JSON extraction first
  const jsonMatch = trimmed.match(/\{[\s\S]*\}/);
  if (jsonMatch) {
    try {
      const obj = JSON.parse(jsonMatch[0]) as {
        status?: string;
        verdict?: string;
        findings?: Array<Record<string, unknown>>;
        defects?: Array<Record<string, unknown>>;
      };
      const rawStatus = String(obj.status || obj.verdict || "").toUpperCase();
      const arr = Array.isArray(obj.findings)
        ? obj.findings
        : Array.isArray(obj.defects)
          ? obj.defects
          : [];
      const findings: DefectFinding[] = arr
        .map((item, idx) => {
          const evidence = String(item.evidence || item.description || "").trim();
          if (!evidence) return null;
          const conf = Number(item.confidence);
          return {
            id: `${tileId}-${idx + 1}`,
            tileId,
            region: tileId.toUpperCase(),
            clock: String(item.clock || defaultClock),
            bbox,
            type: normalizeType(String(item.type || "geometry_anomaly")),
            severity: normalizeSeverity(String(item.severity || "medium")),
            confidence: Number.isFinite(conf) ? Math.max(0.1, Math.min(1, conf)) : 0.65,
            evidence: evidence.slice(0, 260),
            source: "vlm" as const,
          };
        })
        .filter((x): x is DefectFinding => x !== null);

      const hasDefects = findings.length > 0 || rawStatus === "DEFECT";
      return {
        status: hasDefects && findings.length > 0 ? "DEFECT" : "CLEAN",
        findings,
      };
    } catch {
      // Fall through to resilient regex parser for malformed pseudo-JSON from small VLMs
    }
  }

  const upper = trimmed.toUpperCase();
  const negated = /\bNO\s+(?:REAL\s+|VISIBLE\s+|CONFIRMED\s+)?DEFECTS?\b/.test(upper);
  if (upper.includes("STATUS: CLEAN") || (upper.includes("CLEAN") && (negated || !upper.includes("DEFECT")))) {
    return { status: "CLEAN", findings: [] };
  }
  if (upper.includes("DEFECT")) {
    const typeMatch = trimmed.match(/TYPE:\s*([^\n|]+)/i);
    const evMatch = trimmed.match(/EVIDENCE:\s*([^\n|]+)/i);
    return {
      status: "DEFECT",
      findings: [
        {
          id: `${tileId}-1`,
          tileId,
          region: tileId.toUpperCase(),
          clock: defaultClock,
          bbox,
          type: normalizeType(typeMatch?.[1] || trimmed),
          severity: "medium",
          confidence: 0.55,
          evidence: (evMatch?.[1] || trimmed).trim().slice(0, 260),
          source: "vlm",
        },
      ],
    };
  }

  return { status: "CLEAN", findings: [] };
}
