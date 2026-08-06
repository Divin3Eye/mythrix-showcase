/**
 * Self-contained demo — runs with ZERO API keys.
 *
 * Uses a deterministic stub embedder (token-overlap similarity) and a
 * stub chat client (picks the best source and writes a cited sentence),
 * so the full grounding pipeline is exercised end-to-end offline.
 */

import { runPipeline } from "./grounding.js";
import { SourceChunk } from "./types.js";

// --- stub embedder: shared-vocabulary token overlap (no real vectors) ------
// A fixed global vocabulary makes vectors comparable across calls, so cosine
// similarity is meaningful. This stands in for a real embedding model.
const tokenize = (t: string) =>
  t.toLowerCase().replace(/[^a-z0-9\s]/g, "").split(/\s+/).filter(Boolean);

const VOCAB = Array.from(
  new Set(
    [
      "transformer", "attention", "mechanism", "tokens", "relevance", "output",
      "architecture", "rag", "retrieval", "augmented", "generation", "ground",
      "grounding", "cited", "sources", "reduce", "hallucination", "thesis",
      "cite", "factual", "claim", "bibliography", "structured", "baking",
      "soda", "vinegar", "co2", "carbon", "dioxide", "bubbles", "cakes", "rise",
      "students", "cooking", "blog", "unrelated", "chemical", "formula",
      "citric", "acid", "quantum", "entanglement", "evidence", "source",
      "weigh", "generating", "external", "corpora", "answer", "backs",
    ],
  ),
).sort();

export function stubEmbed(text: string): number[] {
  const tokens = tokenize(text);
  const vec = new Array(VOCAB.length).fill(0);
  for (const t of tokens) {
    const i = VOCAB.indexOf(t);
    if (i >= 0) vec[i] += 1;
  }
  const norm = Math.sqrt(vec.reduce((s, v) => s + v * v, 0)) || 1;
  return vec.map((v) => v / norm);
}

// --- stub chat: deterministically emit a cited answer ----------------------
function stubChat(system: string, user: string): Promise<string> {
  const src = user.match(/\[(\d+)\] [^:]+: (.+)/g) ?? [];
  if (src.length === 0) {
    return Promise.resolve("I don't have enough evidence in your sources to answer this.");
  }
  const first = (src[0] ?? "").replace(/^\[\d+\] [^:]+: /, "");
  const answer = `According to [1], ${first} This finding is supported by the source document.`;
  return Promise.resolve(answer);
}

const chunks: SourceChunk[] = [
  {
    id: "c1",
    documentTitle: "Transformer Attention Mechanisms (2024)",
    snippet: "Attention mechanisms allow models to weigh the relevance of different tokens when generating output, which is the core idea behind the transformer architecture.",
  },
  {
    id: "c2",
    documentTitle: "Retrieval-Augmented Generation Survey",
    snippet: "RAG pipelines retrieve evidence from external corpora and ground generated answers in cited sources, significantly reducing hallucination.",
  },
  {
    id: "c3",
    documentTitle: "Thesis Writing Guide",
    snippet: "Students writing a thesis must cite every factual claim and keep a structured bibliography from day one.",
  },
  {
    id: "c4",
    documentTitle: "Unrelated Cooking Blog",
    snippet: "Baking soda reacts with vinegar to produce carbon dioxide bubbles, which makes cakes rise.",
  },
].map((c) => ({ ...c, embedding: stubEmbed(c.snippet) }));

async function main() {
  console.log("=".repeat(60));
  console.log("MYTHRIX GROUNDING PIPELINE — DEMO (no API keys needed)");
  console.log("=".repeat(60));

  // Query 1: well-grounded.
  const q1 = "How do attention mechanisms work in transformers?";
  const r1 = await runPipeline(q1, chunks, stubEmbed, stubChat);
  console.log(`\nQ: ${q1}`);
  console.log(`A: ${r1.answer}`);
  for (const c of r1.citations) {
    console.log(`  [${c.index}] ${c.documentTitle} — confidence ${c.confidence}`);
  }

  // Query 2: no evidence in the corpus → should refuse.
  const q2 = "What is the chemical formula of citric acid?";
  const r2 = await runPipeline(q2, chunks, stubEmbed, stubChat);
  console.log(`\nQ: ${q2}`);
  console.log(`A: ${r2.answer}`);
  console.log(`refused=${r2.refused}  withheld=${r2.withheld.length} item(s)`);

  console.log("\n" + "=".repeat(60));
  console.log("Demo complete. See README for the full pipeline explanation.");
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});
