/**
 * Core types for the citation-grounding pipeline.
 *
 * Everything in this repo is interface-driven so you can plug in any
 * embedder (OpenAI, NIM, local) and any chat LLM (OpenAI-compatible).
 */

/** A document chunk from a notebook, PDF, or web capture. */
export interface SourceChunk {
  id: string;
  documentTitle: string;
  snippet: string;
  /** Optional precomputed embedding vector. */
  embedding?: number[];
}

/** A ranked piece of evidence supporting one sub-claim. */
export interface Evidence {
  chunkId: string;
  documentTitle: string;
  snippet: string;
  score: number;
}

/** A sub-claim extracted from the user's question. */
export interface SubClaim {
  id: string;
  text: string;
  evidence: Evidence[];
}

/** A citation marker pointing back to a source snippet. */
export interface Citation {
  index: number;
  documentTitle: string;
  snippet: string;
  confidence: "high" | "medium" | "low";
}

/** The final grounded answer. */
export interface GroundedAnswer {
  answer: string;
  citations: Citation[];
  /** Sub-claims that failed the evidence floor and were withheld. */
  withheld: string[];
  /** True if the whole answer was refused for lack of evidence. */
  refused: boolean;
}

/** Embedding provider — returns a vector for a text span. Sync or async both work. */
export type Embedder = (text: string) => number[] | Promise<number[]>;

/** Chat LLM — OpenAI-style messages in, text out. */
export interface ChatClient {
  chat(system: string, user: string): Promise<string>;
}
