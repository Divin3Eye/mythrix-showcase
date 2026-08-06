/**
 * Evidence mapping — the stage that makes answers *grounded*.
 *
 * Given a sub-claim and a set of candidate chunks, rank chunks by
 * cosine similarity to the claim's embedding and keep only those
 * above a similarity floor. Anything below the floor is dropped —
 * the pipeline would rather say "I don't know" than guess.
 */

import { Evidence, SourceChunk } from "./types.js";

/** Embedding function: sync or async both supported. */
type EmbedFn = (text: string) => number[] | Promise<number[]>;

/** Cosine similarity between two vectors. */
export function cosineSimilarity(a: number[], b: number[]): number {
  if (a.length !== b.length) throw new Error("embedding dimension mismatch");
  let dot = 0, normA = 0, normB = 0;
  for (let i = 0; i < a.length; i++) {
    dot += a[i] * b[i];
    normA += a[i] * a[i];
    normB += b[i] * b[i];
  }
  const denom = Math.sqrt(normA) * Math.sqrt(normB);
  return denom === 0 ? 0 : dot / denom;
}

export interface EvidenceMapOptions {
  /** Minimum similarity to accept a chunk as evidence. Default 0.35. */
  floor?: number;
  /** Max evidence items per sub-claim. Default 4. */
  topK?: number;
}

export class EvidenceMap {
  static async rank(
    claim: string,
    chunks: SourceChunk[],
    embed: EmbedFn,
    options: EvidenceMapOptions = {},
  ): Promise<Evidence[]> {
    const { floor = 0.35, topK = 4 } = options;
    const claimVec = await embed(claim);

    const scored = chunks
      .filter((c) => c.embedding)
      .map((c) => ({
        evidence: {
          chunkId: c.id,
          documentTitle: c.documentTitle,
          snippet: c.snippet,
          score: cosineSimilarity(claimVec, c.embedding!),
        } satisfies Evidence,
        score: cosineSimilarity(claimVec, c.embedding!),
      }))
      .sort((a, b) => b.score - a.score);

    return scored
      .filter((s) => s.score >= floor)
      .slice(0, topK)
      .map((s) => s.evidence);
  }
}
