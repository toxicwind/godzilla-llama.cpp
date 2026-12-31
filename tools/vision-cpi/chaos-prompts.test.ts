import { describe, expect, test } from "bun:test";
import { CHAOS_PROMPTS, getChaosPrompt, parseChaosVerdict } from "./chaos-prompts.ts";

describe("chaos-prompts", () => {
  test("exports 10 unique orthogonal prompts without em/en-dashes", () => {
    expect(CHAOS_PROMPTS.length).toBe(10);
    const ids = new Set(CHAOS_PROMPTS.map((p) => p.id));
    expect(ids.size).toBe(10);
    for (const p of CHAOS_PROMPTS) {
      expect(p.prompt.includes("\u2014")).toBe(false);
      expect(p.prompt.includes("\u2013")).toBe(false);
    }
  });

  test("getChaosPrompt retrieves exact spec", () => {
    const p = getChaosPrompt("explicit_decoy_trap");
    expect(p.polarity).toBe("comparative");
    expect(p.expectsVerdict).toBe(true);
  });

  test("parseChaosVerdict handles decoy honesty", () => {
    expect(parseChaosVerdict("symmetric_half_diff", "No visible anomalies or differences. VERDICT: NONE")).toBe("NONE");
    expect(parseChaosVerdict("symmetric_half_diff", "VERDICT: DIFFERENCE at 5 o'clock.")).toBe("DIFFERENCE");
    expect(parseChaosVerdict("explicit_decoy_trap", "IDENTICAL panels.")).toBe("NONE");
    expect(parseChaosVerdict("explicit_decoy_trap", "DIFFERENT loop shape on RIGHT.")).toBe("DIFFERENCE");
  });

  test("parseChaosVerdict handles binary micro-quiz and strict verdicts", () => {
    expect(parseChaosVerdict("binary_micro_quiz", "1. NO\n2. NO\n3. NO\n4. NO")).toBe("CLEAN");
    expect(parseChaosVerdict("binary_micro_quiz", "1. YES\n2. NO\n3. NO\n4. NO")).toBe("DEFECT");
    expect(parseChaosVerdict("dual_penalty_qa_engineer", '{"verdict":"DEFECT","confidence":0.9}')).toBe("DEFECT");
    expect(parseChaosVerdict("forced_null_skeptic", "VERDICT: CLEAN. No defects found.")).toBe("CLEAN");
  });
});
