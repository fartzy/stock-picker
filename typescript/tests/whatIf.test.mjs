import assert from "node:assert/strict";
import test from "node:test";
import {
  availableTopPicks, benchmarkDates, compareStrategyToBenchmark, DEFAULT_TRADE_SIZE, loadStrategyBenchmarks, paperBookRequestCap, TRADE_SIZE_RANGE,
  overnightSelectionKey, overnightTradeReturn, selectOvernightExitRows, simulateBook, simulateOvernightHold, simulatePick, simulationDay,
  returnOnAverageDailyCapital, summarizeOvernightExit, summarizeOvernightHistory, summarizeOvernightHold,
  summarizeSelectedOvernightHistory,
} from "../src/whatIf.js";

test("decreasing the default top-pick count reuses one request and slices the loaded data", () => {
  const selections = [5, 4, 3];
  assert.deepEqual(selections.map(paperBookRequestCap), [5, 5, 5]);
  assert.deepEqual(selections.map((requested) => availableTopPicks(requested, 5)), selections);
});

test("larger and all-pick selections display the loaded limit until the response arrives", () => {
  assert.equal(paperBookRequestCap(8), 8);
  assert.equal(availableTopPicks(8, 5), 5);
  assert.equal(availableTopPicks(8, 8), 8);
  assert.equal(paperBookRequestCap(undefined), undefined);
  assert.equal(availableTopPicks(undefined, 5), 5);
  assert.equal(availableTopPicks(undefined, undefined), undefined);
  assert.equal(availableTopPicks(3, undefined), 3);
});

const pick = (session_return, extra = {}) => ({
  ticker: "AAA", rank: 1, predicted: 0.01, open_price: 100, close_price: null,
  session_return, ...extra,
});
const day = (as_of, rank = [], fit = [], extra = {}) => ({
  as_of, rank, fit, rank_avg: null, fit_avg: null, scan_id: "", ...extra,
});
const book = (days) => ({
  days, fit_compound: null, rank_compound: null, fit_days: 0, rank_days: 0,
  kind: "both", top_k: null, n_picks: 0,
});
const options = {
  kind: "both", fitTopK: 2, rankTopK: 2,
  tradeSizes: { rank: DEFAULT_TRADE_SIZE, fit: DEFAULT_TRADE_SIZE },
  lookbackDays: null, asOf: "2026-09-29",
};

test("default is $10K per trade, including losses and flat trades", () => {
  assert.equal(DEFAULT_TRADE_SIZE, 10_000);
  assert.deepEqual(simulatePick(pick(0.02), 10_000), { status: "scored", pnl: 200, endingValue: 10_200 });
  assert.deepEqual(simulatePick(pick(-0.01), 10_000), { status: "scored", pnl: -100, endingValue: 9_900 });
  assert.deepEqual(simulatePick(pick(0), 5_000), { status: "scored", pnl: 0, endingValue: 5_000 });
});

test("period gain compares reused daily capital with one hold stake, without compounding", () => {
  const averageDailyCapital = 50_000;
  assert.equal(returnOnAverageDailyCapital(2858.05, averageDailyCapital), 2858.05 / 50_000);
  assert.equal(returnOnAverageDailyCapital(354.48, averageDailyCapital), 354.48 / 50_000);
  assert.equal(returnOnAverageDailyCapital(-1513.76, 40_000), -1513.76 / 40_000);
  assert.equal(returnOnAverageDailyCapital(null, averageDailyCapital), null);
  assert.equal(returnOnAverageDailyCapital(100, 0), null);
  assert.equal(returnOnAverageDailyCapital(100, NaN), null);
});

test("holding 50% to the observed next open changes only the separate comparison", () => {
  const row = { ...pick(0.02, { close_price: 102 }), hypothetical: simulatePick(pick(0.02), 10_000) };
  const actual = { ticker: "AAA", session: "2026-10-05", next_session: "2026-10-06",
    status: "observed", verified_close: 102, next_open: 103, reason: null };
  const half = simulateOvernightHold(row, actual, 10_000, 0.5);
  assert.deepEqual(half, { status: "observed", incrementalPnl: 50, endingValue: 10_250, includedInTotals: true });
  assert.equal(row.hypothetical.endingValue, 10_200);
  assert.deepEqual(summarizeOvernightHold([half], 200), {
    included: 1, observed: 1, incrementalPnl: 50, scenarioPnl: 250,
  });
});

test("pending next opens and skipped names cannot silently enter a basket total", () => {
  const row = { ...pick(0.02, { close_price: 102 }), hypothetical: simulatePick(pick(0.02), 10_000) };
  const pending = simulateOvernightHold(row, { status: "awaiting_next_open" }, 10_000, 0.3);
  assert.equal(pending.status, "awaiting_next_open");
  assert.deepEqual(summarizeOvernightHold([pending], 200), {
    included: 1, observed: 0, incrementalPnl: 0, scenarioPnl: null,
  });
  const skip = { ...row, hypothetical: simulatePick(pick(0.02, {
    news_blocks: true, news_flag: "corporate action",
  }), 10_000) };
  const observed = simulateOvernightHold(skip, { status: "observed", verified_close: 102, next_open: 103 }, 10_000, 1);
  assert.equal(observed.endingValue, 10_300);
  assert.equal(observed.includedInTotals, false);
  assert.equal(summarizeOvernightHold([observed], null).scenarioPnl, null);
  assert.equal(simulateOvernightHold(row, { status: "observed", verified_close: 101, next_open: 103 }, 10_000, 1).status, "price_mismatch");
});

test("overnight wins compare sale proceeds with the purchase cost, without changing P&L", () => {
  const data = simulateBook(book([day("2026-09-29", [pick(-0.10, { close_price: 90 })])]), options);
  const simulated = data.days[0];
  const row = simulated.rank[0];
  for (const [nextOpen, fraction, expectedReturn, expectedPnl] of [
    [95, 1, -0.05, -500], // Overnight recovery still sells below the $100 purchase.
    [100, 1, 0, 0],
    [105, 1, 0.05, 500],
    [105, 0.5, -0.025, -250], // Half sold at $90 outweighs half sold at $105.
    [110, 0.5, 0, 0],
  ]) {
    const actual = { status: "observed", verified_close: 90, next_open: nextOpen };
    assert.equal(overnightTradeReturn(row, actual, 10_000, fraction), expectedReturn);
    const summary = summarizeOvernightExit(simulated.rank, new Map([["AAA", actual]]),
      10_000, simulated.rank_money, fraction, "down");
    assert.equal(summary.pnl, expectedPnl);
    assert.equal(summary.endingValue, 10_000 + expectedPnl);
  }
  assert.equal(row.hypothetical.pnl, -1000);
});

test("unobserved or mismatched overnight exits cannot become trade wins", () => {
  const base = pick(-0.10, { close_price: 90 });
  const row = { ...base, hypothetical: simulatePick(base, 10_000) };
  for (const actual of [undefined, { status: "awaiting_next_open" }, { status: "unavailable" },
    { status: "observed", verified_close: 80, next_open: 110 }]) {
    assert.equal(overnightTradeReturn(row, actual, 10_000, 1), null);
  }
});

test("all, down-today, and custom exits use the same eligible shares and close baseline", () => {
  const flagged = { news_blocks: true, news_flag: "corporate action" };
  const data = simulateBook(book([day("2026-09-29", [
    pick(-0.02, { ticker: "AAA", close_price: 98 }),
    pick(0.02, { ticker: "BBB", rank: 2, close_price: 102 }),
    pick(-0.05, { ticker: "SKIP", rank: 3, close_price: 95, ...flagged }),
  ])]), { ...options, rankTopK: 3 });
  const simulated = data.days[0];
  const actuals = new Map([
    ["AAA", { status: "observed", verified_close: 98, next_open: 100 }],
    ["BBB", { status: "observed", verified_close: 102, next_open: 99 }],
    ["SKIP", { status: "observed", verified_close: 95, next_open: 110 }],
  ]);
  const summarize = (rule, chosen) => summarizeOvernightExit(
    simulated.rank, actuals, 10_000, simulated.rank_money, 1, rule, chosen,
  );
  assert.deepEqual(selectOvernightExitRows(simulated.rank, "down").map((row) => row.ticker), ["AAA"]);
  assert.deepEqual(summarize("all"), { selected: 2, observed: 2, pnl: -100, endingValue: 19_900, extraPnl: -100 });
  assert.deepEqual(summarize("down"), { selected: 1, observed: 1, pnl: 200, endingValue: 20_200, extraPnl: 200 });
  assert.deepEqual(summarize("custom", new Set(["BBB", "SKIP"])),
    { selected: 1, observed: 1, pnl: -300, endingValue: 19_700, extraPnl: -300 });
  assert.deepEqual(summarize("custom", new Set()),
    { selected: 0, observed: 0, pnl: 0, endingValue: 20_000, extraPnl: 0 });
  assert.equal(simulated.rank_money.pnl, 0);
});

test("a past missing open stays at the close while an incomplete close basket stays blank", () => {
  const data = simulateBook(book([day("2026-09-29", [
    pick(-0.02, { ticker: "AAA", close_price: 98 }),
    pick(0.02, { ticker: "BBB", rank: 2, close_price: 102 }),
  ])]), options);
  const simulated = data.days[0];
  const actuals = new Map([["AAA", { status: "observed", verified_close: 98, next_open: 100 }]]);
  assert.deepEqual(summarizeOvernightExit(simulated.rank, actuals, 10_000, simulated.rank_money, 1, "all"),
    { selected: 2, observed: 1, pnl: 200, endingValue: 20_200, extraPnl: 200 });
  assert.equal(summarizeOvernightExit(simulated.rank, actuals, 10_000, simulated.rank_money, 0.5, "down").pnl, 100);
  const incomplete = simulateBook(book([day("2026-09-29", [
    pick(-0.02, { ticker: "AAA", close_price: 98 }),
    pick(null, { ticker: "BBB", rank: 2, close_price: null }),
  ])]), options).days[0];
  assert.equal(summarizeOvernightExit(incomplete.rank, actuals, 10_000, incomplete.rank_money, 1, "down").pnl, null);
  const mismatch = new Map([["AAA", { status: "observed", verified_close: 97, next_open: 100 }]]);
  assert.equal(summarizeOvernightExit(simulated.rank, mismatch, 10_000, simulated.rank_money, 1, "down").pnl, 0);
  assert.throws(() => summarizeOvernightExit(simulated.rank, actuals, 10_000, simulated.rank_money, NaN, "custom"),
    /Hold fraction/);
});

test("history compares repeatable rules on matched complete live days only", () => {
  const simulated = simulateBook(book([
    day("2026-09-29", [
      pick(-0.02, { ticker: "AAA", close_price: 98 }),
      pick(0.02, { ticker: "BBB", rank: 2, close_price: 102 }),
    ]),
    day("2026-09-28", [pick(-0.01, { ticker: "CCC", close_price: 99 })]),
    day("2026-09-27", [pick(-0.05, { ticker: "DDD", close_price: 95 })], [], { scan_id: "replay" }),
  ]), options);
  const actuals = new Map([["2026-09-29", new Map([
    ["AAA", { status: "observed", verified_close: 98, next_open: 100 }],
    ["BBB", { status: "observed", verified_close: 102, next_open: 99 }],
  ])]]);
  assert.deepEqual(summarizeOvernightHistory(simulated.days, actuals, "rank", 10_000, 1), {
    eligibleDays: 2, matchedDays: 2, baselinePnl: -100, baselineEndingValue: 29_900,
    all: { selected: 3, observed: 2, pnl: -200, endingValue: 29_800, extraPnl: -100 },
    down: { selected: 2, observed: 1, pnl: 100, endingValue: 30_100, extraPnl: 200 },
  });
});

test("top aggregate follows the selected exit rule without requiring other rules to finish", () => {
  const simulated = simulateBook(book([
    day("2026-09-29", [
      pick(-0.02, { ticker: "AAA", close_price: 98 }),
      pick(0.02, { ticker: "BBB", rank: 2, close_price: 102 }),
    ]),
    day("2026-09-28", [pick(-0.01, { ticker: "CCC", close_price: 99 })]),
  ]), options);
  const actuals = new Map([["2026-09-29", new Map([
    ["AAA", { status: "observed", verified_close: 98, next_open: 100 }],
  ])]]);
  const selected = (rule, choices) => summarizeSelectedOvernightHistory(
    simulated.days, actuals, "rank", 10_000, 1, rule, choices,
  );
  assert.deepEqual(selected("down"), { eligibleDays: 2, matchedDays: 2, pnl: 100, endingValue: 30_100 });
  assert.deepEqual(selected("all"), { eligibleDays: 2, matchedDays: 2, pnl: 100, endingValue: 30_100 });
  const custom = new Map([[overnightSelectionKey(simulated.days[0], "rank"), new Set(["AAA"])]]);
  assert.deepEqual(selected("custom", custom), { eligibleDays: 2, matchedDays: 2, pnl: 100, endingValue: 30_100 });
});

test("trade-size slider scales returns through $100K", () => {
  assert.ok(DEFAULT_TRADE_SIZE >= TRADE_SIZE_RANGE.min && DEFAULT_TRADE_SIZE <= TRADE_SIZE_RANGE.max);
  for (const amount of [TRADE_SIZE_RANGE.min, 20_000, 57_000, TRADE_SIZE_RANGE.max]) {
    assert.deepEqual(simulatePick(pick(0.01), amount), {
      status: "scored", pnl: amount / 100, endingValue: amount + amount / 100,
    });
  }
});

test("hard skips show hypothetical end value without entering totals; holds can count", () => {
  for (const value of [null, NaN, Infinity]) {
    assert.equal(simulatePick(pick(value), 10_000).status, "pending");
  }
  assert.deepEqual(simulatePick(pick(0.5, { news_blocks: true, news_flag: "corporate action" }), 10_000), {
    status: "skipped", pnl: null, endingValue: 15_000,
  });
  assert.deepEqual(simulatePick(pick(null, { news_blocks: true, news_flag: "corporate action" }), 10_000), {
    status: "skipped", pnl: null, endingValue: null,
  });
  assert.deepEqual(simulatePick(pick(0.5, { news_blocks: true, news_flag: null }), 10_000), {
    status: "held", pnl: 5_000, endingValue: 15_000,
  });
  for (const amount of [0, -1, NaN, Infinity]) assert.throws(() => simulatePick(pick(0.01), amount), RangeError);
});

test("top 2 means $20K per strategy per day; strategies stay independent", () => {
  const data = book([day("2026-09-29", [pick(0.02), pick(-0.01, { rank: 2 }), pick(0.9, { rank: 3 })],
    [pick(0.03), pick(0.01, { rank: 2 })])]);
  const result = simulateBook(data, options);
  assert.deepEqual(result.rank_money, { pnl: 100, invested: 20_000, endingValue: 20_100, completed: 2, pending: 0 });
  assert.deepEqual(result.fit_money, { pnl: 400, invested: 20_000, endingValue: 20_400, completed: 2, pending: 0 });
  const half = simulateBook(data, { ...options, tradeSizes: { rank: 5_000, fit: 5_000 } });
  assert.equal(half.rank_money.pnl, 50);
  assert.equal(half.fit_money.pnl, 200);
  assert.equal(half.days[0].rank[0].hypothetical.endingValue, 5_100);
  assert.equal(data.days[0].rank[0].hypothetical, undefined); // Pure, no API-data mutation.
});

test("Rank $10K and Fit $5K reconcile separately at pick, day and period levels", () => {
  const data = book([
    day("2026-09-29", [pick(0.02), pick(-0.01, { rank: 2 })], [pick(0.03), pick(0.01, { rank: 2 })]),
    day("2026-09-28", [pick(-0.01)], [pick(-0.02)]),
  ]);
  const result = simulateBook(data, { ...options, tradeSizes: { rank: 10_000, fit: 5_000 } });
  assert.deepEqual(result.days[0].fit[0].hypothetical, { status: "scored", pnl: 150, endingValue: 5_150 });
  assert.deepEqual(result.days[0].fit_money, { pnl: 200, invested: 10_000, endingValue: 10_200, completed: 2, pending: 0 });
  assert.deepEqual(result.fit_money, { pnl: 100, invested: 15_000, endingValue: 15_100, completed: 3, pending: 0 });
  assert.deepEqual(result.rank_money, { pnl: 0, invested: 30_000, endingValue: 30_000, completed: 3, pending: 0 });
  const equalSizes = simulateBook(data, options);
  assert.deepEqual(result.rank_money, equalSizes.rank_money);
  assert.deepEqual(result.days.map((row) => row.rank), equalSizes.days.map((row) => row.rank));
  assert.deepEqual(result.fit_stats, equalSizes.fit_stats); // Sizing does not alter percentage statistics.
  const smallerRank = simulateBook(data, { ...options, tradeSizes: { rank: 5_000, fit: 5_000 } });
  assert.deepEqual(smallerRank.fit_money, result.fit_money);
  assert.deepEqual(smallerRank.days.map((row) => row.fit), result.days.map((row) => row.fit));
  assert.equal(smallerRank.days[0].rank_money.pnl, 50);
  assert.deepEqual(simulateBook(data, { ...options, kind: "fit", tradeSizes: { rank: 10_000, fit: 5_000 } }).fit_money, result.fit_money);
});

test("dollars are additive, not compound profits or an average times top K", () => {
  const result = simulateBook(book([
    day("2026-09-29", [pick(-0.1)]),
    day("2026-09-28", [pick(0.1), pick(0.1, { rank: 2 })]),
  ]), options);
  assert.equal(result.rank_money.pnl, 1_000);
  assert.ok(Math.abs(result.rank_compound - (-0.01)) < 1e-12);
  assert.equal(result.rank_stats.n_scored, 3);
});

test("news blocks do not backfill below top K; pending closes do not dilute totals", () => {
  const result = simulateBook(book([day("2026-09-29", [
    pick(0.9, { news_blocks: true, news_flag: "corporate action" }), pick(null, { rank: 2 }), pick(0.1, { rank: 3 }),
  ])]), options);
  assert.equal(result.rank_money.pnl, null);
  assert.equal(result.rank_money.endingValue, null);
  assert.equal(result.rank_money.invested, 0);
  assert.equal(result.rank_money.pending, 1);
  assert.equal(result.rank_stats.n_avoid, 1);
  assert.equal(result.rank_days, 0);
  assert.equal(result.days[0].rank[0].hypothetical.endingValue, 19_000);
});

test("excluding current blacklist removes historical Rank/Fit picks without backfill", () => {
  const source = book([
    day("2026-09-25", [
      pick(-0.1888889, { ticker: "TDTH", open_price: 1.8, close_price: 1.46 }),
      pick(0.02, { ticker: "AAA", rank: 2, close_price: 102 }),
      pick(0.1, { ticker: "RANK3", rank: 3, close_price: 110 }),
    ], [
      pick(-0.1888889, { ticker: "TDTH", open_price: 1.8, close_price: 1.46 }),
      pick(-0.01, { ticker: "BBB", rank: 2, close_price: 99 }),
      pick(0.1, { ticker: "FIT3", rank: 3, close_price: 110 }),
    ]),
    day("2026-09-26", [pick(0.01, { ticker: "CCC", close_price: 101 })],
      [pick(0.02, { ticker: "DDD", close_price: 102 })]),
  ]);
  const original = simulateBook(source, options);
  const filtered = simulateBook(source, { ...options, excludedTickers: new Set(["TDTH"]) });
  assert.deepEqual(filtered.days[0].rank.map((row) => row.ticker), ["AAA"]);
  assert.deepEqual(filtered.days[0].fit.map((row) => row.ticker), ["BBB"]);
  assert.equal(filtered.days[0].rank_money.pnl, 200);
  assert.equal(filtered.days[0].fit_money.pnl, -100);
  assert.deepEqual(filtered.rank_money, { pnl: 300, invested: 20_000, endingValue: 20_300, completed: 2, pending: 0 });
  assert.deepEqual(filtered.fit_money, { pnl: 100, invested: 20_000, endingValue: 20_100, completed: 2, pending: 0 });
  assert.equal(filtered.rank_stats.n_scored, 2);
  assert.equal(filtered.rank_stats.avg, 0.015);
  assert.deepEqual(compareStrategyToBenchmark(filtered, "rank", {
    returns: { "2026-09-25": 0.01, "2026-09-26": 0.01 },
  }).intraday, { pnl: 200, pct: 0.01 });
  const actuals = new Map([
    ["2026-09-25", new Map([["AAA", { status: "observed", verified_close: 102, next_open: 103 }]])],
    ["2026-09-26", new Map([["CCC", { status: "observed", verified_close: 101, next_open: 101 }]])],
  ]);
  assert.deepEqual(summarizeSelectedOvernightHistory(filtered.days, actuals, "rank", 10_000, 1, "all"), {
    eligibleDays: 2, matchedDays: 2, pnl: 400, endingValue: 20_400,
  });
  assert.equal(summarizeSelectedOvernightHistory(original.days, actuals, "rank", 10_000, 1, "all").matchedDays, 2);
  assert.equal(source.days[0].rank.length, 3); // The stored historical list is untouched.
});

test("completed news holds contribute to totals while hard skips do not", () => {
  const result = simulateBook(book([day("2026-09-29", [
    pick(-0.02, { news_blocks: true, news_flag: null }),
    pick(0.5, { rank: 2, news_blocks: true, news_flag: "corporate action" }),
  ])]), options);
  assert.deepEqual(result.rank_money, { pnl: -200, invested: 10_000, endingValue: 9_800, completed: 1, pending: 0 });
  assert.equal(result.days[0].rank[1].hypothetical.endingValue, 15_000);
  assert.equal(result.rank_stats.n_scored, 1);
  assert.equal(result.rank_stats.n_avoid, 1);
  assert.deepEqual(benchmarkDates(result, "rank"), ["2026-09-29"]);
});

test("news skips stay on by default; switching them off scores only priced saved picks inside top K", () => {
  const flagged = { news_blocks: true, news_flag: "corporate action" };
  const data = book([day("2026-09-29", [
    pick(0.1, { ...flagged, close_price: 110 }),
    pick(null, { ...flagged, rank: 2, close_price: null }),
    pick(0.5, { ...flagged, rank: 3, close_price: 150 }),
  ])]);
  const normal = simulateBook(data, options);
  const included = simulateBook(data, { ...options, applyNewsSkips: false });
  assert.deepEqual(normal.days[0].rank.map((row) => row.hypothetical.status), ["skipped", "skipped"]);
  assert.deepEqual(included.days[0].rank.map((row) => row.hypothetical.status), ["scored", "pending"]);
  assert.deepEqual(included.rank_money, { pnl: 1_000, invested: 10_000, endingValue: 11_000, completed: 1, pending: 1 });
  assert.equal(included.rank_stats.n_scored, 1);
  assert.equal(included.rank_stats.n_avoid, 0);
  assert.equal(included.days[0].rank.length, 2); // No backfill from rank 3.
  assert.equal(data.days[0].rank[0].hypothetical, undefined);
  assert.equal(simulatePick(pick(0.1, { ...flagged }), 10_000, false).status, "pending"); // Missing close.
  assert.equal(simulatePick(pick(0.1, { ...flagged, open_price: null, close_price: 110 }), 10_000, false).status, "pending");
  assert.equal(simulatePick(pick(null, { ...flagged, close_price: 110 }), 10_000, false).status, "pending");
});

test("news toggle reconciles Rank/Fit pick, day, period, stats, benchmark and overnight totals", () => {
  const flagged = { news_blocks: true, news_flag: "corporate action" };
  const data = book([
    day("2026-09-29", [
      pick(0.1, { ...flagged, close_price: 110 }),
      pick(-0.02, { rank: 2, news_blocks: true, news_flag: null, close_price: 98 }),
      pick(0.5, { rank: 3, close_price: 150 }),
    ], [pick(-0.05, { ...flagged, close_price: 95 })]),
    day("2026-09-28", [pick(0.02, { close_price: 102 })], [pick(0.01, { close_price: 101 })]),
  ]);
  const sized = { ...options, tradeSizes: { rank: 10_000, fit: 5_000 } };
  const normal = simulateBook(data, sized);
  const included = simulateBook(data, { ...sized, applyNewsSkips: false });
  assert.equal(normal.days[0].rank_money.pnl, -200);
  assert.equal(included.days[0].rank_money.pnl, 800);
  assert.equal(included.days[0].fit_money.pnl, -250);
  assert.deepEqual(included.rank_money, { pnl: 1_000, invested: 30_000, endingValue: 31_000, completed: 3, pending: 0 });
  assert.deepEqual(included.fit_money, { pnl: -200, invested: 10_000, endingValue: 9_800, completed: 2, pending: 0 });
  assert.equal(included.rank_stats.n_scored, 3);
  assert.equal(included.rank_stats.n_avoid, 0);
  assert.ok(Math.abs(included.rank_stats.avg - (0.1 / 3)) < 1e-12);
  assert.equal(included.rank_stats.avg_ex_news, 0);
  assert.ok(Math.abs(included.rank_compound - 0.0608) < 1e-12);
  assert.equal(included.rank_days, 2);
  assert.equal(included.fit_days, 2);
  assert.deepEqual(benchmarkDates(normal, "fit"), ["2026-09-28"]);
  assert.deepEqual(benchmarkDates(included, "fit"), ["2026-09-28", "2026-09-29"]);
  const spy = { returns: { "2026-09-28": 0.01, "2026-09-29": 0.02 },
    hold: { start: "2026-09-28", end: "2026-09-29", pct: 0.03 } };
  assert.deepEqual(compareStrategyToBenchmark(included, "rank", spy).intraday, { pnl: 500, pct: 500 / 30_000 });
  assert.deepEqual(compareStrategyToBenchmark(included, "fit", spy).intraday, { pnl: 150, pct: 0.015 });
  assert.equal(compareStrategyToBenchmark(included, "fit", spy).holdCapital, 5_000);
  const actual = { status: "observed", verified_close: 110, next_open: 111 };
  const skippedHold = simulateOvernightHold(normal.days[0].rank[0], actual, 10_000, 0.5);
  const includedHold = simulateOvernightHold(included.days[0].rank[0], actual, 10_000, 0.5);
  const heldActual = { status: "observed", verified_close: 98, next_open: 99 };
  const normalBasket = [skippedHold, simulateOvernightHold(normal.days[0].rank[1], heldActual, 10_000, 0.5)];
  const includedBasket = [includedHold, simulateOvernightHold(included.days[0].rank[1], heldActual, 10_000, 0.5)];
  assert.equal(skippedHold.includedInTotals, false);
  assert.equal(includedHold.includedInTotals, true);
  assert.deepEqual(summarizeOvernightHold(normalBasket, normal.days[0].rank_money.pnl), {
    included: 1, observed: 1, incrementalPnl: 50, scenarioPnl: -150,
  });
  assert.deepEqual(summarizeOvernightHold(includedBasket, included.days[0].rank_money.pnl), {
    included: 2, observed: 2, incrementalPnl: 100, scenarioPnl: 900,
  });
});

test("news toggle scores replay rows in their own card without adding them to live period totals", () => {
  const flagged = { news_blocks: true, news_flag: "corporate action", close_price: 140 };
  const data = book([
    day("2026-09-29", [pick(0.01, { close_price: 101 })]),
    day("2026-09-29", [pick(0.4, flagged)], [], { scan_id: "replay-1" }),
  ]);
  const normal = simulateBook(data, options);
  const included = simulateBook(data, { ...options, applyNewsSkips: false });
  assert.equal(normal.days[1].rank_money.pnl, null);
  assert.equal(included.days[1].rank_money.pnl, 4_000);
  assert.equal(included.rank_money.pnl, 100);
  assert.equal(included.rank_stats.n_scored, 1);
  assert.deepEqual(benchmarkDates(included, "rank"), ["2026-09-29"]);
});

test("line-item cents reconcile with day and period totals", () => {
  const result = simulateBook(book([
    day("2026-09-29", [pick(0.0000014), pick(0.0000014, { rank: 2 })]),
    day("2026-09-28", [pick(-0.0000014)]),
  ]), options);
  assert.equal(result.days[0].rank_money.pnl, 0.02);
  assert.equal(result.days[1].rank_money.pnl, -0.01);
  assert.equal(result.rank_money.pnl, 0.01);
  assert.equal(result.rank_money.endingValue, 30_000.01);
});

test("rolling 2/3 week windows include today and the correct lower boundary", () => {
  const data = book(["2026-09-30", "2026-09-29", "2026-09-16", "2026-09-15", "2026-09-09", "2026-09-08"]
    .map((as_of) => day(as_of, [pick(0.01)])));
  const two = simulateBook(data, { ...options, lookbackDays: 14 });
  assert.deepEqual(two.days.map((row) => row.as_of), ["2026-09-29", "2026-09-16"]);
  assert.equal(two.from, "2026-09-16");
  assert.equal(two.rank_money.pnl, 200);
  const three = simulateBook(data, { ...options, lookbackDays: 21 });
  assert.equal(three.from, "2026-09-09");
  assert.equal(three.rank_money.pnl, 400);
  assert.equal(simulateBook(data, options).rank_money.pnl, 500); // Future day never included.
});

test("date windows cross month/year boundaries and use Chicago's day", () => {
  assert.equal(simulationDay(new Date("2026-09-30T02:00:00Z")), "2026-09-29");
  assert.equal(simulationDay(new Date("2026-01-15T05:30:00Z")), "2026-01-14");
  assert.equal(simulateBook(book([]), { ...options, asOf: "2026-01-05", lookbackDays: 14 }).from, "2025-12-23");
});

test("replays display their own dollars without duplicating live totals", () => {
  const result = simulateBook(book([
    day("2026-09-29", [pick(0.01)]),
    day("2026-09-29", [pick(0.5)], [], { scan_id: "replay-1" }),
  ]), options);
  assert.equal(result.days[1].rank_money.pnl, 5_000);
  assert.equal(result.rank_money.pnl, 100);
  assert.equal(result.rank_days, 1);
  assert.equal(result.rank_stats.n, 1);
});

test("single-strategy and empty selections remain consistent", () => {
  const data = book([day("2026-09-29", [pick(0.01)], [pick(-0.01)])]);
  const rankOnly = simulateBook(data, { ...options, kind: "rank" });
  assert.equal(rankOnly.fit_money.pnl, null);
  assert.equal(rankOnly.days[0].fit.length, 0);
  const fitOnly = simulateBook(data, { ...options, kind: "fit" });
  assert.equal(fitOnly.rank_money.pnl, null);
  const empty = simulateBook(book([]), options);
  assert.equal(empty.rank_money.pnl, null);
  assert.equal(empty.fit_money.endingValue, null);
});

test("Rank and Fit SPY comparisons honor independent sizing, top K and active dates", () => {
  const result = simulateBook(book([
    day("2026-09-29", [pick(0.01), pick(0.02, { rank: 2 }), pick(0.9, { rank: 3 })], [pick(0.01)]),
    day("2026-09-28", [pick(0.01)], [pick(null)]),
  ]), { ...options, tradeSizes: { rank: 10_000, fit: 5_000 } });
  assert.deepEqual(benchmarkDates(result, "rank"), ["2026-09-28", "2026-09-29"]);
  assert.deepEqual(benchmarkDates(result, "fit"), ["2026-09-29"]);
  const spy = {
    returns: { "2026-09-28": -0.01, "2026-09-29": 0.02 },
    hold: { start: "2026-09-28", end: "2026-09-29", pct: 0.03 },
  };
  const rank = compareStrategyToBenchmark(result, "rank", spy);
  assert.deepEqual(rank.intraday, { pnl: 300, pct: 0.01 });
  assert.equal(rank.intradayCapital, 30_000);
  assert.equal(rank.holdCapital, 15_000);
  assert.ok(Math.abs(rank.hold.pct - 0.0197) < 1e-12);
  assert.equal(rank.hold.pnl, 295.5);
  const fit = compareStrategyToBenchmark(result, "fit", spy);
  assert.deepEqual(fit.intraday, { pnl: 100, pct: 0.02 });
  assert.equal(fit.holdCapital, 5_000);
  assert.deepEqual(fit.hold, { pnl: null, pct: null }); // This response covers Rank's different interval.
});

test("skips, pending closes, and replay rows do not create SPY exposure", () => {
  const result = simulateBook(book([
    day("2026-09-29", [pick(0.01, { news_blocks: true, news_flag: "corporate action" }), pick(null, { rank: 2 })]),
    day("2026-09-28", [pick(0.01), pick(0.02, { rank: 2 })]),
    day("2026-09-28", [pick(0.5)], [], { scan_id: "replay" }),
  ]), options);
  assert.deepEqual(benchmarkDates(result, "rank"), ["2026-09-28"]);
  const rank = compareStrategyToBenchmark(result, "rank", {
    returns: { "2026-09-28": -0.01, "2026-09-29": 0.5 },
    hold: { start: "2026-09-28", end: "2026-09-29", pct: 0.1 },
  });
  assert.equal(rank.activeDays, 1);
  assert.deepEqual(rank.intraday, { pnl: -200, pct: -0.01 });
  assert.equal(rank.hold.pnl, null);
});

test("missing SPY sessions are excluded from the intraday denominator, not treated as flat", () => {
  const result = simulateBook(book([
    day("2026-09-29", [pick(0.01), pick(0.01, { rank: 2 })]),
    day("2026-09-25", [pick(0.01)]),
  ]), options);
  const rank = compareStrategyToBenchmark(result, "rank", {
    returns: { "2026-09-25": 0.01 },
    hold: { start: "2026-09-25", end: "2026-09-29", pct: -0.02 },
  });
  assert.equal(rank.matchedDays, 1);
  assert.equal(rank.activeDays, 2);
  assert.equal(rank.intradayCapital, 10_000);
  assert.deepEqual(rank.intraday, { pnl: 100, pct: 0.01 });
  assert.equal(rank.holdCapital, 15_000);
  assert.ok(Math.abs(rank.hold.pct - (-0.0102)) < 1e-12);
  assert.equal(rank.hold.pnl, -153); // First day's open, then continuous hold through intervening days.
  assert.deepEqual(compareStrategyToBenchmark(result, "rank", null).intraday, { pnl: null, pct: null });
});

test("missing or shifted SPY hold interval is never presented as the selected interval", () => {
  const result = simulateBook(book([
    day("2026-09-29", [pick(0.01)]), day("2026-09-28", [pick(0.01)]),
  ]), options);
  for (const hold of [null, { start: "2026-09-27", end: "2026-09-29", pct: 0.01 },
    { start: "2026-09-28", end: "2026-09-29", pct: NaN }]) {
    const comparison = compareStrategyToBenchmark(result, "rank", { returns: {}, hold });
    assert.deepEqual(comparison.hold, { pnl: null, pct: null });
    assert.equal(comparison.holdFrom, null);
  }
});

test("duplicate tickers remain distinct selected picks; invalid SPY returns never produce NaN", () => {
  const result = simulateBook(book([
    day("2026-09-29", [pick(0.01), pick(0.02, { rank: 2 })]),
  ]), options);
  assert.equal(result.rank_money.completed, 2);
  const missing = compareStrategyToBenchmark(result, "rank", { returns: { "2026-09-29": NaN } });
  assert.equal(missing.intraday.pnl, null);
  assert.equal(missing.intraday.pct, null);
  assert.equal(missing.intradayCapital, 0);
  const flat = compareStrategyToBenchmark(result, "rank", { returns: { "2026-09-29": 0 } });
  assert.deepEqual(flat.intraday, { pnl: 0, pct: 0 });
});

test("a one-day SPY buy-and-hold is that day's open-to-close return", () => {
  const result = simulateBook(book([day("2026-09-29", [pick(0.01)])]), options);
  const hold = { start: "2026-09-29", end: "2026-09-29", pct: 0 };
  const comparison = compareStrategyToBenchmark(result, "rank", {
    returns: { "2026-09-29": 0.025 }, hold,
  });
  assert.equal(comparison.hold.pnl, 250);
  assert.ok(Math.abs(comparison.hold.pct - 0.025) < 1e-12);
  assert.equal(comparison.holdCapital, 10_000);
  assert.deepEqual(compareStrategyToBenchmark(result, "rank", { returns: {}, hold }).hold,
    { pnl: null, pct: null }); // First open is unknown.
});

test("benchmark loads deduplicate matching date sets and keep strategy failures independent", async () => {
  const calls = [];
  const fetcher = async (dates) => {
    calls.push(dates.join(","));
    if (dates[0] === "2026-09-28") throw new Error("old API: 404");
    return { returns: { "2026-09-29": 0.01 } };
  };
  const result = await loadStrategyBenchmarks(["2026-09-28"], ["2026-09-29"], fetcher);
  assert.match(result.rank.error, /404/);
  assert.equal(result.rank.response, null);
  assert.equal(result.fit.error, null);
  assert.equal(result.fit.response.returns["2026-09-29"], 0.01);
  const shared = await loadStrategyBenchmarks(["2026-09-29"], ["2026-09-29"], fetcher);
  assert.equal(shared.rank, shared.fit);
  assert.deepEqual(calls, ["2026-09-28", "2026-09-29", "2026-09-29"]);
});

test("historical benchmark cache reuses successes, retries failures, and never caches today", async () => {
  const cache = new Map();
  let calls = 0;
  const fetcher = async () => {
    calls += 1;
    if (calls === 1) throw new Error("temporary");
    return { returns: { "2026-09-28": 0.01, "2026-09-29": 0.02 } };
  };
  const first = await loadStrategyBenchmarks(["2026-09-28"], [], fetcher, cache, "2026-09-29");
  assert.match(first.rank.error, /temporary/);
  await loadStrategyBenchmarks(["2026-09-28"], [], fetcher, cache, "2026-09-29");
  await loadStrategyBenchmarks(["2026-09-28"], [], fetcher, cache, "2026-09-29");
  assert.equal(calls, 2);
  await loadStrategyBenchmarks(["2026-09-29"], [], fetcher, cache, "2026-09-29");
  await loadStrategyBenchmarks(["2026-09-29"], [], fetcher, cache, "2026-09-29");
  assert.equal(calls, 4);
});
