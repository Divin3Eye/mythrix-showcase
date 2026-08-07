# Mythrix Showcase — Citation-Grounded Research Pipeline

> **Concept demo, not product code.** This is a clean, MIT-licensed reference implementation of the core engineering idea behind [Mythrix](https://xohosting.in) — an AI research workspace where **every answer is clickable back to its source**.

<p align="center">
  <img src="assets/pipeline.png" alt="Mythrix grounding pipeline" width="700">
</p>

## The problem

LLMs hallucinate. For students writing theses, that's not a bug — it's a trust killer. A research tool that can't show *where* an answer came from is just a confident liar.

**Mythrix's answer:** make grounding the contract. The pipeline never lets a claim into the final answer without an attached, verifiable source — and it can refuse when evidence is weak.

## The pipeline

```
retrieve → decompose → evidence-map → synthesize → self-critique → cite → stream
```

| Stage | What it does |
|---|---|
| **retrieve** | Hybrid search (pgvector embeddings + PostgreSQL full-text) over the user's notebooks |
| **decompose** | Break the question into atomic sub-claims that each need support |
| **evidence-map** | Rank candidate passages per sub-claim; drop anything below a similarity floor |
| **synthesize** | Draft the answer **only from the mapped evidence** — no outside knowledge |
| **self-critique** | Re-check each sentence: is this claim backed by a mapped passage? If not, flag or drop |
| **cite** | Attach `[n]` markers that link to the exact source snippet |
| **stream** | Send the answer + citations to the UI as they're produced |

## This repo

A minimal, dependency-free TypeScript implementation of the **evidence-map → synthesize → self-critique → cite** stages — the part that makes answers *grounded*. It works with any embedding source and any LLM that speaks OpenAI-style chat completions, so you can swap in your own keys.

**How it was built:** as an **AI-native builder**, I directed AI agents to write and iterate on this code, then reviewed and verified the results myself (typecheck, tests, and the demo output shown below). This repo is a concept demo of Mythrix's core idea — a real pattern, shown honestly.

```ts
import { EvidenceMap, Synthesize, SelfCritique } from "./src/grounding";

const evidence = await EvidenceMap.rank(question, passages, embed);
const draft = await Synthesize.fromEvidence(question, evidence, chat);
const verified = await SelfCritique.check(draft, evidence, chat);
// → { answer, citations: [{ index, source, snippet, confidence }] }
```

### What's intentionally NOT here
- The Mythrix product codebase (closed-source, commercial)
- The domain instruction system (versioned prompt templates — internal IP)
- Any credentials, keys, or Supabase schema

## Run it

```bash
npm install
npm run demo          # runs a self-contained demo with a tiny local "LLM stub"
npm test              # unit tests for the grounding stages
```

The demo uses a stub LLM (a deterministic passage-picker) so it runs **with zero API keys**. To plug in real models, implement the `Embedder` and `ChatClient` interfaces in `src/types.ts` — they're OpenAI-compatible.

## Stack this is built for

`TypeScript` · `Next.js` · `React` · `Supabase` · `PostgreSQL` · `pgvector` · `LangChain`

## Why this matters

Grounding is the difference between a chatbot and a research tool. This pipeline is the pattern behind Mythrix's core promise: **every claim → source, no hallucinations.**

---

MIT © Divine Ey3 · [xohosting.in](https://xohosting.in)