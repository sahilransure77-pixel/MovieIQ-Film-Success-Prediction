export interface RawMovieRow {
  budget: number | null;
  revenue: number | null;
  popularity: number | null;
  runtime: number | null;
  vote_average: number | null;
  title: string;
  genres: string;
}

export interface CleanMovie {
  id: number;
  title: string;
  genres: string[];
  genresClean: string;
  primaryGenre: string;
  genreCount: number;
  budget: number;
  revenue: number;
  budgetMillions: number;
  revenueMillions: number;
  logBudget: number;
  profitMillions: number;
  roiPct: number;
  popularity: number;
  runtime: number;
  voteAverage: number;
  success: 0 | 1;
}

export interface PrepSummary {
  rawRows: number;
  droppedMissingCore: number;
  removedZeroFinancial: number;
  imputedRuntime: number;
  imputedVoteAverage: number;
  imputedPopularity: number;
  filledMissingGenres: number;
  cleanRows: number;
  successCount: number;
  unsuccessfulCount: number;
  successRatePct: number;
}

export interface SummaryStatRow {
  label: string;
  count: number;
  mean: number;
  std: number;
  min: number;
  median: number;
  max: number;
}

export interface TTestResult {
  feature: string;
  meanSuccess: number;
  meanFail: number;
  tStat: number;
  df: number;
  pValue: number;
  significant: boolean;
}

export interface ChiSquareResult {
  name: string;
  h0: string;
  h1: string;
  chi2: number;
  dof: number;
  pValue: number;
  significant: boolean;
  rows: Array<{ label: string; unsuccessful: number; successful: number; hitRate: number }>;
}

export interface StatisticalReport {
  tTests: TTestResult[];
  chiGenre: ChiSquareResult | null;
  chiVote: ChiSquareResult | null;
}

interface TreeNode {
  featureIndex?: number;
  threshold?: number;
  left?: TreeNode;
  right?: TreeNode;
  probSuccess?: number;
}

export interface RandomForestBundle {
  trees: TreeNode[];
  featureNames: string[];
  genres: string[];
  trainSize: number;
  testSize: number;
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  confusionMatrix: [[number, number], [number, number]];
  featureImportances: Array<{ feature: string; displayName: string; importance: number }>;
}

// ---------------------------------------------------------------------------
// CSV Parsing & Genre Extraction
// ---------------------------------------------------------------------------
function splitCsvLine(line: string): string[] {
  const result: string[] = [];
  let current = '';
  let inQuotes = false;

  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (ch === '"') {
      if (inQuotes && line[i + 1] === '"') {
        current += '"';
        i++;
      } else {
        inQuotes = !inQuotes;
      }
    } else if (ch === ',' && !inQuotes) {
      result.push(current.trim());
      current = '';
    } else {
      current += ch;
    }
  }
  result.push(current.trim());
  return result;
}

export function parseGenres(raw: string): string[] {
  const text = (raw ?? '').trim();
  if (!text || text.toLowerCase() === 'nan' || text === '[]') return [];

  if (text.startsWith('[') && text.endsWith(']')) {
    try {
      const normalized = text.replace(/'/g, '"');
      const parsed = JSON.parse(normalized);
      if (Array.isArray(parsed)) {
        const names = parsed
          .map((item) => (typeof item === 'string' ? item : item?.name))
          .filter((v): v is string => typeof v === 'string' && v.trim().length > 0)
          .map((v) => v.trim());
        if (names.length > 0) return Array.from(new Set(names));
      }
    } catch {
      // Fallback to delimiter parsing
    }
  }

  const delimiter = text.includes('|') ? '|' : ',';
  return Array.from(
    new Set(
      text
        .split(delimiter)
        .map((s) => s.trim())
        .filter((s) => s.length > 0)
    )
  );
}

function parseNullableNumber(val: string | undefined): number | null {
  if (val === undefined) return null;
  const trimmed = val.trim();
  if (!trimmed || trimmed.toLowerCase() === 'nan') return null;
  const num = Number(trimmed);
  return Number.isFinite(num) ? num : null;
}

export function parseMoviesCsv(csvText: string): RawMovieRow[] {
  const lines = csvText
    .replace(/\r\n/g, '\n')
    .replace(/\r/g, '\n')
    .split('\n')
    .filter((l) => l.trim().length > 0);

  if (lines.length < 2) return [];

  const headers = splitCsvLine(lines[0]).map((h) => h.toLowerCase().trim());
  const idx = {
    budget: headers.indexOf('budget'),
    revenue: headers.indexOf('revenue'),
    popularity: headers.indexOf('popularity'),
    runtime: headers.indexOf('runtime'),
    vote_average: headers.indexOf('vote_average'),
    title: headers.indexOf('title'),
    genres: headers.indexOf('genres'),
  };

  if (Object.values(idx).some((i) => i === -1)) {
    throw new Error('CSV must include columns: budget, revenue, popularity, runtime, vote_average, title, genres.');
  }

  const rows: RawMovieRow[] = [];
  for (let i = 1; i < lines.length; i++) {
    const cols = splitCsvLine(lines[i]);
    if (cols.length < headers.length) continue;
    rows.push({
      budget: parseNullableNumber(cols[idx.budget]),
      revenue: parseNullableNumber(cols[idx.revenue]),
      popularity: parseNullableNumber(cols[idx.popularity]),
      runtime: parseNullableNumber(cols[idx.runtime]),
      vote_average: parseNullableNumber(cols[idx.vote_average]),
      title: (cols[idx.title] ?? '').trim(),
      genres: (cols[idx.genres] ?? '').trim(),
    });
  }
  return rows;
}

function medianOf(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 0 ? (sorted[mid - 1] + sorted[mid]) / 2 : sorted[mid];
}

export function cleanAndEngineer(rawRows: RawMovieRow[]): {
  movies: CleanMovie[];
  prep: PrepSummary;
} {
  const rawCount = rawRows.length;
  const coreValid = rawRows.filter(
    (r) => r.title.length > 0 && r.budget !== null && r.revenue !== null
  );
  const droppedMissingCore = rawCount - coreValid.length;

  const nonZero = coreValid.filter((r) => (r.budget ?? 0) > 0 && (r.revenue ?? 0) > 0);
  const removedZeroFinancial = coreValid.length - nonZero.length;

  const medRuntime = medianOf(nonZero.map((r) => r.runtime).filter((v): v is number => v !== null));
  const medVote = medianOf(nonZero.map((r) => r.vote_average).filter((v): v is number => v !== null));
  const medPop = medianOf(nonZero.map((r) => r.popularity).filter((v): v is number => v !== null));

  let imputedRuntime = 0;
  let imputedVoteAverage = 0;
  let imputedPopularity = 0;
  let filledMissingGenres = 0;

  const movies: CleanMovie[] = nonZero.map((r, index) => {
    const budget = r.budget as number;
    const revenue = r.revenue as number;

    let runtime = r.runtime;
    if (runtime === null) {
      runtime = medRuntime;
      imputedRuntime++;
    }

    let voteAverage = r.vote_average;
    if (voteAverage === null) {
      voteAverage = medVote;
      imputedVoteAverage++;
    }

    let popularity = r.popularity;
    if (popularity === null) {
      popularity = medPop;
      imputedPopularity++;
    }

    let parsedGenres = parseGenres(r.genres);
    if (parsedGenres.length === 0) {
      parsedGenres = ['Unknown'];
      filledMissingGenres++;
    }

    const success: 0 | 1 = revenue > budget ? 1 : 0;

    return {
      id: index + 1,
      title: r.title,
      genres: parsedGenres,
      genresClean: parsedGenres.join(', '),
      primaryGenre: parsedGenres[0],
      genreCount: parsedGenres.length,
      budget,
      revenue,
      budgetMillions: budget / 1_000_000,
      revenueMillions: revenue / 1_000_000,
      logBudget: Math.log1p(budget),
      profitMillions: (revenue - budget) / 1_000_000,
      roiPct: ((revenue - budget) / budget) * 100,
      popularity,
      runtime,
      voteAverage,
      success,
    };
  });

  const successCount = movies.filter((m) => m.success === 1).length;
  const cleanRows = movies.length;

  return {
    movies,
    prep: {
      rawRows: rawCount,
      droppedMissingCore,
      removedZeroFinancial,
      imputedRuntime,
      imputedVoteAverage,
      imputedPopularity,
      filledMissingGenres,
      cleanRows,
      successCount,
      unsuccessfulCount: cleanRows - successCount,
      successRatePct: cleanRows > 0 ? (successCount / cleanRows) * 100 : 0,
    },
  };
}

export function getUniqueGenres(movies: CleanMovie[]): string[] {
  const set = new Set<string>();
  for (const m of movies) {
    for (const g of m.genres) {
      if (g !== 'Unknown') set.add(g);
    }
  }
  return Array.from(set).sort();
}

export function computeSummaryStats(movies: CleanMovie[]): SummaryStatRow[] {
  const specs: Array<{ label: string; extract: (m: CleanMovie) => number }> = [
    { label: 'Budget ($M)', extract: (m) => m.budgetMillions },
    { label: 'Revenue ($M)', extract: (m) => m.revenueMillions },
    { label: 'Popularity', extract: (m) => m.popularity },
    { label: 'Runtime (min)', extract: (m) => m.runtime },
    { label: 'Vote Average', extract: (m) => m.voteAverage },
    { label: 'ROI (%)', extract: (m) => m.roiPct },
  ];

  return specs.map(({ label, extract }) => {
    const vals = movies.map(extract);
    const n = vals.length;
    if (n === 0) {
      return { label, count: 0, mean: 0, std: 0, min: 0, median: 0, max: 0 };
    }
    const mean = vals.reduce((a, b) => a + b, 0) / n;
    const variance =
      n > 1 ? vals.reduce((acc, v) => acc + (v - mean) ** 2, 0) / (n - 1) : 0;
    const sorted = [...vals].sort((a, b) => a - b);
    return {
      label,
      count: n,
      mean,
      std: Math.sqrt(variance),
      min: sorted[0],
      median: medianOf(vals),
      max: sorted[sorted.length - 1],
    };
  });
}

// ---------------------------------------------------------------------------
// Exact Mathematical Distribution Functions (SciPy-equivalent p-values)
// ---------------------------------------------------------------------------
function lnGamma(z: number): number {
  const coef = [
    76.18009172947146, -86.50532032941677, 24.01409824083091,
    -1.231739572450155, 0.001208650973866179, -0.000005395239384953,
  ];
  let x = z;
  let y = z;
  let tmp = x + 5.5;
  tmp -= (x + 0.5) * Math.log(tmp);
  let ser = 1.000000000190015;
  for (let j = 0; j < 6; j++) {
    y += 1;
    ser += coef[j] / y;
  }
  return -tmp + Math.log((2.5066282746310005 * ser) / x);
}

function betaContinuedFraction(a: number, b: number, x: number): number {
  const maxIter = 200;
  const eps = 3e-14;
  const fpMin = 1e-30;

  const qab = a + b;
  const qap = a + 1;
  const qam = a - 1;
  let c = 1;
  let d = 1 - (qab * x) / qap;
  if (Math.abs(d) < fpMin) d = fpMin;
  d = 1 / d;
  let h = d;

  for (let m = 1; m <= maxIter; m++) {
    const m2 = 2 * m;
    let aa = (m * (b - m) * x) / ((qam + m2) * (a + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < fpMin) d = fpMin;
    c = 1 + aa / c;
    if (Math.abs(c) < fpMin) c = fpMin;
    d = 1 / d;
    h *= d * c;

    aa = (-(a + m) * (qab + m) * x) / ((a + m2) * (qap + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < fpMin) d = fpMin;
    c = 1 + aa / c;
    if (Math.abs(c) < fpMin) c = fpMin;
    d = 1 / d;
    const del = d * c;
    h *= del;
    if (Math.abs(del - 1) < eps) break;
  }
  return h;
}

function betainc(a: number, b: number, x: number): number {
  if (x <= 0) return 0;
  if (x >= 1) return 1;
  const bt = Math.exp(
    lnGamma(a + b) - lnGamma(a) - lnGamma(b) + a * Math.log(x) + b * Math.log(1 - x)
  );
  if (x < (a + 1) / (a + b + 2)) {
    return (bt * betaContinuedFraction(a, b, x)) / a;
  }
  return 1 - (bt * betaContinuedFraction(b, a, 1 - x)) / b;
}

function studentTTwoTailedP(tAbs: number, df: number): number {
  if (!Number.isFinite(tAbs) || df <= 0) return 1;
  const x = df / (df + tAbs * tAbs);
  return Math.min(1, Math.max(0, betainc(df / 2, 0.5, x)));
}

function gammaUpperP(a: number, x: number): number {
  if (x <= 0) return 1;
  if (a <= 0) return 0;
  const gln = lnGamma(a);
  if (x < a + 1) {
    let ap = a;
    let sum = 1 / a;
    let del = sum;
    for (let n = 1; n <= 200; n++) {
      ap += 1;
      del *= x / ap;
      sum += del;
      if (Math.abs(del) < Math.abs(sum) * 3e-14) break;
    }
    const lower = sum * Math.exp(-x + a * Math.log(x) - gln);
    return Math.min(1, Math.max(0, 1 - lower));
  }
  let b = x + 1 - a;
  let c = 1 / 1e-30;
  let d = 1 / b;
  let h = d;
  for (let i = 1; i <= 200; i++) {
    const an = -i * (i - a);
    b += 2;
    d = an * d + b;
    if (Math.abs(d) < 1e-30) d = 1e-30;
    c = b + an / c;
    if (Math.abs(c) < 1e-30) c = 1e-30;
    d = 1 / d;
    const del = d * c;
    h *= del;
    if (Math.abs(del - 1) < 3e-14) break;
  }
  return Math.min(1, Math.max(0, Math.exp(-x + a * Math.log(x) - gln) * h));
}

function chiSquarePValue(chi2: number, dof: number): number {
  if (chi2 <= 0 || dof <= 0) return 1;
  return gammaUpperP(dof / 2, chi2 / 2);
}

// ---------------------------------------------------------------------------
// Statistical Testing (Welch's T-Test & Chi-Square Test)
// ---------------------------------------------------------------------------
export function runStatisticalTests(movies: CleanMovie[]): StatisticalReport {
  const hits = movies.filter((m) => m.success === 1);
  const misses = movies.filter((m) => m.success === 0);

  const specs: Array<{ label: string; extract: (m: CleanMovie) => number }> = [
    { label: 'Popularity Score', extract: (m) => m.popularity },
    { label: 'Vote Average', extract: (m) => m.voteAverage },
    { label: 'Runtime (minutes)', extract: (m) => m.runtime },
    { label: 'Budget ($ Millions)', extract: (m) => m.budgetMillions },
  ];

  const tTests: TTestResult[] = [];
  for (const { label, extract } of specs) {
    const a = hits.map(extract);
    const b = misses.map(extract);
    if (a.length < 2 || b.length < 2) continue;

    const meanA = a.reduce((s, v) => s + v, 0) / a.length;
    const meanB = b.reduce((s, v) => s + v, 0) / b.length;
    const varA = a.reduce((s, v) => s + (v - meanA) ** 2, 0) / (a.length - 1);
    const varB = b.reduce((s, v) => s + (v - meanB) ** 2, 0) / (b.length - 1);
    const seA = varA / a.length;
    const seB = varB / b.length;
    const denom = Math.sqrt(seA + seB);
    const tStat = denom > 0 ? (meanA - meanB) / denom : 0;
    const dfNum = (seA + seB) ** 2;
    const dfDen = (seA * seA) / (a.length - 1) + (seB * seB) / (b.length - 1);
    const df = dfDen > 0 ? dfNum / dfDen : a.length + b.length - 2;
    const pValue = studentTTwoTailedP(Math.abs(tStat), df);

    tTests.push({
      feature: label,
      meanSuccess: meanA,
      meanFail: meanB,
      tStat,
      df,
      pValue,
      significant: pValue < 0.05,
    });
  }

  function computeChiSquare(
    name: string,
    h0: string,
    h1: string,
    buckets: Map<string, { fail: number; hit: number }>
  ): ChiSquareResult | null {
    const validEntries = Array.from(buckets.entries()).filter(
      ([, c]) => c.fail + c.hit >= 5
    );
    if (validEntries.length < 2) return null;

    const totalFail = validEntries.reduce((s, [, c]) => s + c.fail, 0);
    const totalHit = validEntries.reduce((s, [, c]) => s + c.hit, 0);
    const grandTotal = totalFail + totalHit;
    if (totalFail === 0 || totalHit === 0) return null;

    let chi2 = 0;
    const rows = validEntries.map(([label, c]) => {
      const rowTotal = c.fail + c.hit;
      const expFail = (rowTotal * totalFail) / grandTotal;
      const expHit = (rowTotal * totalHit) / grandTotal;
      if (expFail > 0) chi2 += (c.fail - expFail) ** 2 / expFail;
      if (expHit > 0) chi2 += (c.hit - expHit) ** 2 / expHit;
      return {
        label,
        unsuccessful: c.fail,
        successful: c.hit,
        hitRate: (c.hit / rowTotal) * 100,
      };
    });

    const dof = validEntries.length - 1;
    const pValue = chiSquarePValue(chi2, dof);
    return {
      name,
      h0,
      h1,
      chi2,
      dof,
      pValue,
      significant: pValue < 0.05,
      rows: rows.sort((a, b) => b.hitRate - a.hitRate),
    };
  }

  const genreBuckets = new Map<string, { fail: number; hit: number }>();
  for (const m of movies) {
    const entry = genreBuckets.get(m.primaryGenre) ?? { fail: 0, hit: 0 };
    if (m.success === 1) entry.hit++;
    else entry.fail++;
    genreBuckets.set(m.primaryGenre, entry);
  }

  const voteBuckets = new Map<string, { fail: number; hit: number }>([
    ['High Rated (≥ 6.5)', { fail: 0, hit: 0 }],
    ['Standard Rated (< 6.5)', { fail: 0, hit: 0 }],
  ]);
  for (const m of movies) {
    const key = m.voteAverage >= 6.5 ? 'High Rated (≥ 6.5)' : 'Standard Rated (< 6.5)';
    const entry = voteBuckets.get(key)!;
    if (m.success === 1) entry.hit++;
    else entry.fail++;
  }

  return {
    tTests,
    chiGenre: computeChiSquare(
      'Primary Genre vs. Box Office Success',
      'Film success is independent of primary genre.',
      'Film success rate depends significantly on primary genre.',
      genreBuckets
    ),
    chiVote: computeChiSquare(
      'Audience Rating Tier (≥ 6.5 vs < 6.5) vs. Success',
      'Box office success is independent of whether vote average reaches 6.5.',
      'Movies rated ≥ 6.5 exhibit a significantly different success rate.',
      voteBuckets
    ),
  };
}

export function computeCorrelationMatrix(movies: CleanMovie[]): {
  labels: string[];
  matrix: number[][];
} {
  const specs: Array<{ label: string; get: (m: CleanMovie) => number }> = [
    { label: 'Budget', get: (m) => m.budgetMillions },
    { label: 'Revenue', get: (m) => m.revenueMillions },
    { label: 'Popularity', get: (m) => m.popularity },
    { label: 'Runtime', get: (m) => m.runtime },
    { label: 'Vote Avg', get: (m) => m.voteAverage },
    { label: 'Genres', get: (m) => m.genreCount },
    { label: 'Success', get: (m) => m.success },
  ];

  const vectors = specs.map((s) => movies.map(s.get));
  const means = vectors.map((v) => v.reduce((a, b) => a + b, 0) / Math.max(1, v.length));

  const matrix = specs.map((_, i) =>
    specs.map((__, j) => {
      if (i === j) return 1;
      const vi = vectors[i];
      const vj = vectors[j];
      const mi = means[i];
      const mj = means[j];
      let num = 0;
      let denI = 0;
      let denJ = 0;
      for (let k = 0; k < vi.length; k++) {
        const di = vi[k] - mi;
        const dj = vj[k] - mj;
        num += di * dj;
        denI += di * di;
        denJ += dj * dj;
      }
      const den = Math.sqrt(denI * denJ);
      return den > 0 ? num / den : 0;
    })
  );

  return { labels: specs.map((s) => s.label), matrix };
}

// ---------------------------------------------------------------------------
// Real Random Forest Classifier (CART + Bootstrap Aggregating, No Leakage)
// ---------------------------------------------------------------------------
function createSeededRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function buildFeatureVector(
  movie: {
    budget: number;
    popularity: number;
    runtime: number;
    voteAverage: number;
    genres: string[];
  },
  allGenres: string[]
): number[] {
  const base = [
    movie.budget,
    Math.log1p(movie.budget),
    movie.popularity,
    movie.runtime,
    movie.voteAverage,
    Math.max(1, movie.genres.length),
  ];
  const genreSet = new Set(movie.genres);
  for (const g of allGenres) {
    base.push(genreSet.has(g) ? 1 : 0);
  }
  return base;
}

function giniFromCounts(pos: number, total: number): number {
  if (total === 0) return 0;
  const p = pos / total;
  return 1 - p * p - (1 - p) * (1 - p);
}

function fitDecisionTree(
  X: number[][],
  y: number[],
  sampleIndices: number[],
  featureImportanceAcc: number[],
  maxFeatures: number,
  maxDepth: number,
  minSamplesLeaf: number,
  rng: () => number,
  depth = 0
): TreeNode {
  const n = sampleIndices.length;
  let posCount = 0;
  for (const idx of sampleIndices) posCount += y[idx];
  const probSuccess = n > 0 ? posCount / n : 0.5;

  if (depth >= maxDepth || n < minSamplesLeaf * 2 || posCount === 0 || posCount === n) {
    return { probSuccess };
  }

  const numFeatures = X[0].length;
  const featPool = Array.from({ length: numFeatures }, (_, i) => i);
  for (let i = featPool.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [featPool[i], featPool[j]] = [featPool[j], featPool[i]];
  }
  const chosenFeatures = featPool.slice(0, maxFeatures);

  const parentGini = giniFromCounts(posCount, n);
  let bestGain = 0;
  let bestFeature = -1;
  let bestThreshold = 0;

  for (const fIdx of chosenFeatures) {
    const pairs = sampleIndices
      .map((idx) => ({ val: X[idx][fIdx], label: y[idx] }))
      .sort((a, b) => a.val - b.val);

    let leftCount = 0;
    let leftPos = 0;

    for (let i = 0; i < pairs.length - 1; i++) {
      leftCount++;
      leftPos += pairs[i].label;
      if (pairs[i].val === pairs[i + 1].val) continue;
      const rightCount = n - leftCount;
      if (leftCount < minSamplesLeaf || rightCount < minSamplesLeaf) continue;

      const rightPos = posCount - leftPos;
      const weightedGini =
        (leftCount / n) * giniFromCounts(leftPos, leftCount) +
        (rightCount / n) * giniFromCounts(rightPos, rightCount);
      const gain = parentGini - weightedGini;

      if (gain > bestGain) {
        bestGain = gain;
        bestFeature = fIdx;
        bestThreshold = (pairs[i].val + pairs[i + 1].val) / 2;
      }
    }
  }

  if (bestFeature === -1 || bestGain <= 1e-6) {
    return { probSuccess };
  }

  featureImportanceAcc[bestFeature] += n * bestGain;

  const leftIndices: number[] = [];
  const rightIndices: number[] = [];
  for (const idx of sampleIndices) {
    if (X[idx][bestFeature] <= bestThreshold) leftIndices.push(idx);
    else rightIndices.push(idx);
  }

  if (leftIndices.length === 0 || rightIndices.length === 0) {
    return { probSuccess };
  }

  return {
    featureIndex: bestFeature,
    threshold: bestThreshold,
    left: fitDecisionTree(
      X,
      y,
      leftIndices,
      featureImportanceAcc,
      maxFeatures,
      maxDepth,
      minSamplesLeaf,
      rng,
      depth + 1
    ),
    right: fitDecisionTree(
      X,
      y,
      rightIndices,
      featureImportanceAcc,
      maxFeatures,
      maxDepth,
      minSamplesLeaf,
      rng,
      depth + 1
    ),
  };
}

function predictTreeProb(node: TreeNode, row: number[]): number {
  let curr: TreeNode | undefined = node;
  while (curr && curr.featureIndex !== undefined && curr.threshold !== undefined) {
    curr = row[curr.featureIndex] <= curr.threshold ? curr.left : curr.right;
  }
  return curr?.probSuccess ?? 0.5;
}

export function trainRandomForest(movies: CleanMovie[]): RandomForestBundle {
  const genres = getUniqueGenres(movies);
  const featureNames = [
    'budget',
    'log_budget',
    'popularity',
    'runtime',
    'vote_average',
    'genre_count',
    ...genres.map((g) => `genre_${g}`),
  ];

  const X = movies.map((m) => buildFeatureVector(m, genres));
  const y = movies.map((m) => m.success);

  // Stratified 80/20 split
  const rng = createSeededRng(42);
  const posIndices = y.map((v, i) => (v === 1 ? i : -1)).filter((i) => i !== -1);
  const negIndices = y.map((v, i) => (v === 0 ? i : -1)).filter((i) => i !== -1);

  const shuffle = (arr: number[]) => {
    for (let i = arr.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [arr[i], arr[j]] = [arr[j], arr[i]];
    }
  };
  shuffle(posIndices);
  shuffle(negIndices);

  const posTestCount = Math.max(1, Math.round(posIndices.length * 0.2));
  const negTestCount = Math.max(1, Math.round(negIndices.length * 0.2));

  const testIndices = [
    ...posIndices.slice(0, posTestCount),
    ...negIndices.slice(0, negTestCount),
  ];
  const trainIndices = [
    ...posIndices.slice(posTestCount),
    ...negIndices.slice(negTestCount),
  ];

  const XTrain = trainIndices.map((i) => X[i]);
  const yTrain = trainIndices.map((i) => y[i]);
  const importanceAcc = new Array(featureNames.length).fill(0);

  const numTrees = 65;
  const maxFeatures = Math.max(3, Math.round(Math.sqrt(featureNames.length)));
  const trees: TreeNode[] = [];

  for (let t = 0; t < numTrees; t++) {
    const bootIndices: number[] = [];
    for (let i = 0; i < XTrain.length; i++) {
      bootIndices.push(Math.floor(rng() * XTrain.length));
    }
    trees.push(
      fitDecisionTree(XTrain, yTrain, bootIndices, importanceAcc, maxFeatures, 8, 4, rng)
    );
  }

  let tp = 0;
  let tn = 0;
  let fp = 0;
  let fn = 0;

  for (const idx of testIndices) {
    const row = X[idx];
    const prob = trees.reduce((acc, tr) => acc + predictTreeProb(tr, row), 0) / trees.length;
    const pred = prob >= 0.5 ? 1 : 0;
    const actual = y[idx];
    if (actual === 1 && pred === 1) tp++;
    else if (actual === 0 && pred === 0) tn++;
    else if (actual === 0 && pred === 1) fp++;
    else fn++;
  }

  const totalTest = Math.max(1, testIndices.length);
  const accuracy = (tp + tn) / totalTest;
  const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
  const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;

  const impSum = importanceAcc.reduce((a, b) => a + b, 0) || 1;
  const displayMap: Record<string, string> = {
    budget: 'Production Budget',
    log_budget: 'Log(Budget)',
    popularity: 'Popularity Score',
    runtime: 'Runtime (min)',
    vote_average: 'Vote Average',
    genre_count: 'Genre Count',
  };

  const featureImportances = featureNames
    .map((f, i) => ({
      feature: f,
      displayName: displayMap[f] ?? f.replace('genre_', 'Genre: '),
      importance: importanceAcc[i] / impSum,
    }))
    .sort((a, b) => b.importance - a.importance);

  return {
    trees,
    featureNames,
    genres,
    trainSize: trainIndices.length,
    testSize: testIndices.length,
    accuracy,
    precision,
    recall,
    f1,
    confusionMatrix: [
      [tn, fp],
      [fn, tp],
    ],
    featureImportances,
  };
}

export function predictMovieSuccess(
  bundle: RandomForestBundle,
  input: {
    budgetMillions: number;
    popularity: number;
    runtime: number;
    voteAverage: number;
    genres: string[];
  }
): { predictedSuccess: boolean; probSuccess: number; probFail: number } {
  const vec = buildFeatureVector(
    {
      budget: input.budgetMillions * 1_000_000,
      popularity: input.popularity,
      runtime: input.runtime,
      voteAverage: input.voteAverage,
      genres: input.genres,
    },
    bundle.genres
  );

  const probSuccess =
    bundle.trees.reduce((sum, tree) => sum + predictTreeProb(tree, vec), 0) /
    Math.max(1, bundle.trees.length);
  const probFail = 1 - probSuccess;

  return {
    predictedSuccess: probSuccess >= 0.5,
    probSuccess,
    probFail,
  };
}
