import { describe, expect, it } from "vitest";
import { cosineSimilarity, EvidenceMap } from "./evidence-map.js";
import { runPipeline } from "./grounding.js";
import { SourceChunk } from "./types.js";

const embed = (t: string) => {
  const tokens = t.toLowerCase().split(/\s+/);
  const dim = 64;
  const vec = new Array(dim).fill(0);
  for (let i = 0; i < tokens.length; i++) {
    const h = [...tokens[i]].reduce((a, ch) => (a * 31 + ch.charCodeAt(0)) >>> 0, 7);
    vec[h % dim] += 1;
  }
  const norm = Math.sqrt(vec.reduce((s, v) => s + v * v, 0)) || 1;
  return vec.map((v) => v / norm);
};

const makeChunk = (id: string, title: string, snippet: string): SourceChunk => ({
  id,
  documentTitle: title,
  snippet,
  embedding: embed(snippet),
});

describe("cosineSimilarity", () => {
  it("returns 1 for identical vectors", () => {
    expect(cosineSimilarity([1, 0, 0], [1, 0, 0])).toBeCloseTo(1, 6);
  });
  it("returns 0 for orthogonal vectors", () => {
    expect(cosineSimilarity([1, 0], [0, 1])).toBeCloseTo(0, 6);
  });
  it("throws on dimension mismatch", () => {
    expect(() => cosineSimilarity([1], [1, 2])).toThrow();
  });
});

describe("EvidenceMap", () => {
  it("keeps only chunks above the floor", async () => {
    const chunks = [makeChunk("a", "Doc A", "attention transformers"), makeChunk("b", "Doc B", "cake recipes baking")];
    const ev = await EvidenceMap.rank("transformer attention", chunks, embed, { floor: 0.3, topK: 4 });
    expect(ev.length).toBe(1);
    expect(ev[0].chunkId).toBe("a");
  });
  it("returns empty when nothing clears the floor", async () => {
    const chunks = [makeChunk("a", "Doc A", "cake recipes baking soda")];
    const ev = await EvidenceMap.rank("quantum entanglement", chunks, embed, { floor: 0.5 });
    expect(ev).toEqual([]);
  });
});

describe("runPipeline", () => {
  const good = [
    makeChunk("g1", "Attention Paper", "attention mechanisms allow models to weigh token relevance in the transformer"),
    makeChunk("g2", "RAG Survey", "retrieval pipelines ground answers in cited sources and reduce hallucination"),
  ];
  const chat = (system: string, user: string) => {
    const has = /\[1\]|\[2\]/.test(user);
    return Promise.resolve(
      has
        ? "According to [1], attention mechanisms weigh token relevance. This is supported by the source."
        : "I don't have enough evidence to answer this.",
    );
  };

  it("produces a cited answer when evidence exists", async () => {
    const r = await runPipeline("how does attention work in transformers", good, embed, chat, { floor: 0.05 });
    expect(r.refused).toBe(false);
    expect(r.citations.length).toBeGreaterThan(0);
    expect(r.answer).toContain("[1]");
  });

  it("refuses when no evidence passes the floor", async () => {
    const r = await runPipeline("chemistry of baking soda volcanoes", good, embed, chat);
    expect(r.refused).toBe(true);
    expect(r.citations).toEqual([]);
  });
});
