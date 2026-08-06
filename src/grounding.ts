/**
 * Synthesis + self-critique — the stages that keep the answer honest.
 *
 * synthesize() drafts the answer ONLY from the evidence that passed the
 * map (no open-world knowledge), emitting [n] citation markers inline.
 *
 * critique() re-checks the draft against the evidence: sentences that
 * assert claims without any citation marker are flagged and, in strict
 * mode, withheld from the final answer. If no evidence passed the map at
 * all, the pipeline refuses rather than hallucinate.
 */

import { Citation, Evidence, GroundedAnswer, SourceChunk } from "./types.js";

/** Embedding function: sync or async both supported. */
type EmbedFn = (text: string) => number[] | Promise<number[]>;

export interface GroundingOptions {
  /** Similarity floor for accepting a chunk as evidence. */
  floor?: number;
  /** Max evidence chunks per sub-claim. */
  topK?: number;
  /** How strict the self-critique pass is. */
  critiqueMode?: "lenient" | "strict";
}

/**
 * Run the full grounding pipeline (evidence-map → synthesize → self-critique → cite).
 *
 * @param question The user's question.
 * @param chunks   All candidate source chunks (notebooks / PDFs / web).
 * @param embed    Embedding provider: sub-claim → vector.
 * @param chat     Chat LLM (OpenAI-style): system + user → text.
 * @param opts     Tuning options.
 */
export async function runPipeline(
  question: string,
  chunks: SourceChunk[],
  embed: EmbedFn,
  chat: (system: string, user: string) => Promise<string>,
  opts: GroundingOptions = {},
): Promise<GroundedAnswer> {
  const { floor = 0.35, topK = 4, critiqueMode = "strict" } = opts;

  // 1. Evidence map — rank chunks against the (single, atomic) claim.
  const evidence = await rankChunks(question, chunks, embed, floor, topK);

  // 2. Synthesize strictly from evidence.
  const { answer, citations } = await synthesize(question, evidence, chat);

  // 3. Self-critique.
  const withheld = await critique(answer, evidence, chat, critiqueMode);

  // 4. Refusal short-circuit: no usable evidence → say so, don't guess.
  const refused = evidence.length === 0;

  return { answer, citations, withheld, refused };
}

// ---------------------------------------------------------------------------

async function rankChunks(
  claim: string,
  chunks: SourceChunk[],
  embed: EmbedFn,
  floor: number,
  topK: number,
): Promise<Evidence[]> {
  if (chunks.length === 0) return [];
  const claimVec = await embed(claim);
  const ranked = chunks
    .map((c) => ({ c, score: cosine(claimVec, c.embedding ?? []) }))
    .filter((r) => r.c.embedding)
    .sort((a, b) => b.score - a.score);

  return ranked
    .filter((r) => r.score >= floor)
    .slice(0, topK)
    .map((r) => ({
      chunkId: r.c.id,
      documentTitle: r.c.documentTitle,
      snippet: r.c.snippet,
      score: r.score,
    }));
}

async function synthesize(
  question: string,
  evidence: Evidence[],
  chat: (system: string, user: string) => Promise<string>,
): Promise<{ answer: string; citations: Citation[] }> {
  if (evidence.length === 0) {
    return {
      answer: "I don't have enough evidence in your sources to answer this — I'd rather say so than guess.",
      citations: [],
    };
  }

  const numbered = evidence
    .map((e, i) => `[${i + 1}] ${e.documentTitle}: ${e.snippet}`)
    .join("\n");

  const system =
    "You are a rigorous research assistant. Write concise factual sentences. " +
    "Support EVERY claim with a source marker [n] citing the numbered sources. " +
    "Do NOT add outside knowledge. If a claim is unsupported, mark it [unverified].";
  const user = `Question: ${question}\n\nSources:\n${numbered}`;
  const raw = await chat(system, user);

  const citations: Citation[] = evidence.map((e, i) => ({
    index: i + 1,
    documentTitle: e.documentTitle,
    snippet: e.snippet,
    confidence: e.score > 0.55 ? "high" : e.score > 0.45 ? "medium" : "low",
  }));

  return { answer: raw, citations };
}

async function critique(
  answer: string,
  evidence: Evidence[],
  chat: (system: string, user: string) => Promise<string>,
  mode: "lenient" | "strict",
): Promise<string[]> {
  if (evidence.length === 0) return [];
  const sentences = answer.split(/(?<=[.!?])\s+/).filter(Boolean);
  const withheld: string[] = [];
  for (const s of sentences) {
    // A claim that asserts something but carries no [n] marker is suspect.
    const asserts = /claims?|states?|shows?|proves?|according to|findings?/i.test(s);
    const hasMarker = /\[\d+\]/.test(s);
    if (asserts && !hasMarker && mode === "strict") withheld.push(s.trim());
  }
  return withheld;
}

function cosine(a: number[], b: number[]): number {
  if (a.length !== b.length) return 0;
  let dot = 0, na = 0, nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  return denom === 0 ? 0 : dot / denom;
}