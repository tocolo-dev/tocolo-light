import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdtempSync, writeFileSync, rmSync } from "node:fs";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { stripTypeScriptTypes } from "node:module";
// Usage: node scripts/replay_card_prompts.mjs CHECKOUT WORK_DIRECTORY
// Only the pinned local game engine and text formatter are loaded. Provider
// clients, benchmark runners and archived model responses are never executed.
const [repo, work] = process.argv.slice(2);
if (!repo || !work)
  throw new Error(
    "Expected the archive checkout and a directory with zod installed",
  );
const rev = "c70356f131fe0616efb299c9b3de457ffc503c11";
const git = (args) =>
  execFileSync("git", ["-C", repo, ...args], {
    encoding: "utf8",
    maxBuffer: 32 << 20,
  });
const read = (name) => git(["show", rev + ":" + name]);
const dir = mkdtempSync(join(resolve(work), "replay-"));
try {
  writeFileSync(join(dir, "package.json"), '{"type":"module"}');
  for (const name of [
    "deck",
    "handEvaluator",
    "engine",
    "rng",
    "rules",
    "validation",
    "views",
    "prompts",
  ]) {
    const path =
      name === "prompts"
        ? "packages/benchmark/src/agents/prompts.ts"
        : "packages/engine/src/" + name + ".ts";
    writeFileSync(
      join(dir, name + ".js"),
      stripTypeScriptTypes(read(path), { mode: "transform" }),
    );
  }
  const { GameEngine } = await import(pathToFileURL(join(dir, "engine.js")));
  const { DEFAULT_SYSTEM_PROMPT, buildUserPrompt } = await import(
    pathToFileURL(join(dir, "prompts.js"))
  );
  const fileNames = git(["ls-tree", "-r", "--name-only", rev, "runs"])
    .trim()
    .split("\n")
    .filter((n) => n.endsWith("/games/game-0000.json"));
  for (const name of fileNames) {
    const game = JSON.parse(read(name));
    const run = name.split("/")[1];
    const config = JSON.parse(read("runs/" + run + "/summary.json")).config;
    const engine = new GameEngine({
      ...config,
      id: game.gameId,
      seed: game.seed,
      autoAdvanceHand: true,
    });
    const seats = game.players.toSorted((a, b) => a.seatIndex - b.seatIndex);
    for (const seat of seats)
      assert(
        engine.addPlayer({
          id: seat.playerId,
          name: seat.name,
          seatIndex: seat.seatIndex,
        }).ok,
      );
    assert(
      engine.startGame({
        preserveSeatOrder: true,
        dealerSeatIndex: game.hands[0].dealerSeatIndex,
      }).ok,
    );
    // Re-run even unsuccessful decisions: their recorded fallback actions affect
    // the cards, chips and history visible to later successful decisions.
    for (const row of game.traces) {
      if (engine.getPhase() === "PAYOUT") assert(engine.advanceToNextHand().ok);
      const view = engine.getPlayerView(row.playerId);
      const hand = game.hands[row.handNumber - 1];
      const player = hand.players[row.playerId];
      assert.equal(view.phase, row.phase);
      assert.equal(view.handNumber + 1, row.handNumber);
      assert.equal(view.self.chips, player.chipsBefore);
      if (row.phase === "SELECTING")
        assert.deepEqual(
          view.legalActions.selecting.availableCards,
          player.dealtHand,
        );
      else assert.deepEqual(view.self.pocketHands, player.pocketHands);
      const contestant = config.contestants.find((entry) => entry.id === row.contestantId);
      assert(contestant);
      if (
        contestant.type === "openrouter" &&
        row.attempts === 1 &&
        !row.usedFallback &&
        !row.timedOut &&
        row.promptTokens > 0
      ) {
        const user = buildUserPrompt(
          view,
          engine.getHandHistory(),
          contestant.memoryHands ?? 5,
          config.timeoutsMs[row.phase],
        );
        console.log(
          JSON.stringify({
            model: row.model,
            run,
            hand: row.handNumber,
            phase: row.phase,
            user,
            system: contestant.systemPromptOverride ?? DEFAULT_SYSTEM_PROMPT,
            input: row.promptTokens,
          }),
        );
      }
      assert(engine.submitAction(row.playerId, row.action).ok);
    }
    const history = engine.getHandHistory();
    assert.equal(history.length, game.hands.length);
    // The deterministic engine generates new wall-clock timestamps during replay.
    for (const [idx, hand] of history.entries()) {
      const { completedAt: replayTime, ...replayed } = hand;
      const { completedAt: originalTime, ...archived } = game.hands[idx];
      assert.deepEqual(replayed, archived);
    }
  }
} finally {
  rmSync(dir, { recursive: true });
}
