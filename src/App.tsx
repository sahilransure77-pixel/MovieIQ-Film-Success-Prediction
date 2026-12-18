import React, { useMemo, useRef, useState } from 'react';
import { ArrowDownRight, Film, RotateCcw, Search, Upload, X } from 'lucide-react';
import defaultMoviesCsv from '../MovieIQ/data/movies.csv?raw';
import { CodeExportView } from './components/CodeExportView';
import { EdaCharts } from './components/EdaCharts';
import { GoogleDriveWorkspace } from './components/GoogleDriveWorkspace';
import {
  cleanAndEngineer,
  computeSummaryStats,
  getUniqueGenres,
  parseMoviesCsv,
  predictMovieSuccess,
  runStatisticalTests,
  trainRandomForest,
} from './lib/movieiqEngine';

export default function App() {
  const [csvText, setCsvText] = useState<string>(defaultMoviesCsv);
  const [datasetLabel, setDatasetLabel] = useState<string>('movies.csv');
  const [uploadError, setUploadError] = useState<string | null>(null);
  const [showPythonModal, setShowPythonModal] = useState<boolean>(false);

  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const { movies, prep } = useMemo(() => {
    const raw = parseMoviesCsv(csvText);
    return cleanAndEngineer(raw);
  }, [csvText]);

  const allGenres = useMemo(() => getUniqueGenres(movies), [movies]);

  // Interactive Explorer filters
  const [selectedGenre, setSelectedGenre] = useState<string>('All');
  const [minVote, setMinVote] = useState<number>(3.5);
  const [searchQuery, setSearchQuery] = useState<string>('');

  const filteredMovies = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return movies.filter((m) => {
      const genreMatch = selectedGenre === 'All' || m.genres.includes(selectedGenre);
      const voteMatch = m.voteAverage >= minVote;
      const searchMatch =
        q.length === 0 ||
        m.title.toLowerCase().includes(q) ||
        m.genresClean.toLowerCase().includes(q);
      return genreMatch && voteMatch && searchMatch;
    });
  }, [movies, selectedGenre, minVote, searchQuery]);

  const summaryStats = useMemo(() => computeSummaryStats(filteredMovies), [filteredMovies]);
  const statReport = useMemo(() => runStatisticalTests(filteredMovies), [filteredMovies]);
  const rfBundle = useMemo(() => trainRandomForest(movies), [movies]);

  // Live Predictor state
  const [predBudget, setPredBudget] = useState<number>(48);
  const [predPopularity, setPredPopularity] = useState<number>(46);
  const [predRuntime, setPredRuntime] = useState<number>(118);
  const [predVote, setPredVote] = useState<number>(6.9);
  const [predGenres, setPredGenres] = useState<string[]>(['Action', 'Adventure']);

  const prediction = useMemo(() => {
    const validGenres = predGenres.filter((g) => allGenres.includes(g));
    return predictMovieSuccess(rfBundle, {
      budgetMillions: predBudget,
      popularity: predPopularity,
      runtime: predRuntime,
      voteAverage: predVote,
      genres: validGenres.length > 0 ? validGenres : [allGenres[0] ?? 'Drama'],
    });
  }, [rfBundle, predBudget, predPopularity, predRuntime, predVote, predGenres, allGenres]);

  const genrePeers = useMemo(() => {
    const target = predGenres[0];
    if (!target) return movies;
    const matched = movies.filter((m) => m.genres.includes(target));
    return matched.length > 0 ? matched : movies;
  }, [movies, predGenres]);

  const handleFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      try {
        const text = String(reader.result ?? '');
        const parsed = parseMoviesCsv(text);
        const cleaned = cleanAndEngineer(parsed);
        if (cleaned.movies.length < 15) {
          setUploadError('CSV must contain at least 15 valid records with budget > 0 and revenue > 0.');
          return;
        }
        setUploadError(null);
        setCsvText(text);
        setDatasetLabel(file.name);
        setSelectedGenre('All');
      } catch (err) {
        setUploadError(err instanceof Error ? err.message : 'Unable to parse CSV file.');
      }
    };
    reader.readAsText(file);
  };

  const resetToDefaultDataset = () => {
    setCsvText(defaultMoviesCsv);
    setDatasetLabel('movies.csv');
    setUploadError(null);
    setSelectedGenre('All');
    setMinVote(3.5);
    setSearchQuery('');
  };

  const handleLoadFromDrive = (driveCsvText: string, filename: string) => {
    const parsed = parseMoviesCsv(driveCsvText);
    const cleaned = cleanAndEngineer(parsed);
    if (cleaned.movies.length < 15) {
      throw new Error(
        `"${filename}" must contain at least 15 valid records with budget > 0 and revenue > 0.`
      );
    }
    setUploadError(null);
    setCsvText(driveCsvText);
    setDatasetLabel(filename);
    setSelectedGenre('All');
  };

  const togglePredGenre = (genre: string) => {
    setPredGenres((prev) =>
      prev.includes(genre)
        ? prev.length > 1
          ? prev.filter((g) => g !== genre)
          : prev
        : [...prev, genre]
    );
  };

  const hitCount = filteredMovies.filter((m) => m.success === 1).length;
  const hitRate = filteredMovies.length > 0 ? (hitCount / filteredMovies.length) * 100 : 0;
  const medianBudget = summaryStats.find((s) => s.label === 'Budget ($M)')?.median ?? 0;
  const medianRevenue = summaryStats.find((s) => s.label === 'Revenue ($M)')?.median ?? 0;

  return (
    <div className="min-h-screen bg-[#0B0F19] text-[#F8FAFC] flex flex-col">
      {/* Top Navigation Bar — 3-Zone Contract */}
      <header className="sticky top-0 z-30 border-b border-[#1F2937] bg-[#0B0F19]/95 backdrop-blur-md">
        <div className="max-w-[1280px] mx-auto px-6 h-16 flex items-center justify-between gap-8">
          <a
            href="#top"
            className="font-display text-lg font-bold tracking-tight text-slate-50 whitespace-nowrap shrink-0"
          >
            MovieIQ
          </a>

          <nav className="hidden md:flex items-center gap-7 text-sm font-medium text-slate-300">
            <a href="#predictor" className="hover:text-white transition-colors whitespace-nowrap shrink-0">
              Predictor
            </a>
            <a href="#explorer" className="hover:text-white transition-colors whitespace-nowrap shrink-0">
              Explorer
            </a>
            <a href="#statistics" className="hover:text-white transition-colors whitespace-nowrap shrink-0">
              Statistics
            </a>
            <a href="#model" className="hover:text-white transition-colors whitespace-nowrap shrink-0">
              Model
            </a>
            <a href="#drive" className="hover:text-white transition-colors whitespace-nowrap shrink-0">
              Drive
            </a>
          </nav>

          <div className="flex items-center gap-3 shrink-0">
            <a
              href="#predictor"
              className="px-4 py-2 text-xs font-semibold bg-amber-500 hover:bg-amber-400 text-slate-950 rounded-lg transition-colors whitespace-nowrap shrink-0"
            >
              Predict Film
            </a>
          </div>
        </div>
      </header>

      <main id="top" className="flex-1">
        {/* Hero Section */}
        <section className="relative border-b border-[#1F2937] overflow-hidden">
          <div className="max-w-[1280px] mx-auto px-6 py-16 lg:py-24">
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-10 items-stretch">
              <div className="lg:col-span-6 flex flex-col justify-center space-y-6">
                <div className="text-xs font-medium text-amber-400">
                  Predictive Box Office Intelligence · Random Forest &amp; SciPy Inference
                </div>

                <h1
                  className="font-display font-bold tracking-tight text-slate-50 leading-[1.08]"
                  style={{ fontSize: 'clamp(2.25rem, 4vw, 3.5rem)', textWrap: 'balance' }}
                >
                  Predict Film Success Before Theatrical Release.
                </h1>

                <p className="text-base text-slate-300 leading-relaxed max-w-xl">
                  Evaluate whether a motion picture will cross profitability (Revenue &gt; Budget)
                  using pre-release production budgets, audience buzz, runtime, rating signals, and
                  genre composition without post-release data leakage.
                </p>

                <div className="flex flex-wrap items-center gap-5 pt-2">
                  <a
                    href="#predictor"
                    className="inline-flex items-center gap-2 px-5 py-3 text-sm font-semibold bg-amber-500 hover:bg-amber-400 text-slate-950 rounded-lg transition-colors whitespace-nowrap shrink-0"
                  >
                    <span>Launch Success Predictor</span>
                    <ArrowDownRight className="w-4 h-4" />
                  </a>
                  <a
                    href="#explorer"
                    className="text-sm font-medium text-slate-300 hover:text-white underline underline-offset-4 decoration-slate-600 hover:decoration-slate-300 transition-colors whitespace-nowrap shrink-0"
                  >
                    Explore {movies.length} Analyzed Films
                  </a>
                </div>
              </div>

              <div className="lg:col-span-6">
                <div className="relative h-full min-h-[280px] lg:min-h-[380px] rounded-xl overflow-hidden border border-[#1F2937] bg-[#111827]">
                  <img
                    src="/src/assets/images/hero_cinema_analytics.jpg"
                    alt="Modern dark cinema screening room with warm amber lighting"
                    referrerPolicy="no-referrer"
                    className="w-full h-full object-cover"
                  />
                  <div className="absolute inset-0 bg-gradient-to-t from-[#0B0F19]/85 via-[#0B0F19]/20 to-transparent" />
                  <div className="absolute bottom-5 left-5 right-5 flex flex-wrap items-center justify-between gap-4 text-xs text-slate-200">
                    <span className="font-medium">Commercial Success Rule: Revenue &gt; Budget</span>
                    <span className="font-mono tabular-nums text-amber-300">
                      Holdout Accuracy {(rfBundle.accuracy * 100).toFixed(1)}%
                    </span>
                  </div>
                </div>
              </div>
            </div>

            {/* 4-Column KPI Strip below Hero Split */}
            <div className="mt-12 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
              <div className="bg-[#111827] border border-[#1F2937] rounded-xl p-5">
                <div className="text-xs text-slate-400">Clean Film Dataset</div>
                <div className="mt-1.5 text-2xl font-display font-bold font-mono tabular-nums text-slate-50">
                  {prep.cleanRows.toLocaleString()}
                </div>
                <div className="mt-1 text-xs text-slate-400 font-mono tabular-nums">
                  {prep.removedZeroFinancial} zero-financial rows cleaned
                </div>
              </div>

              <div className="bg-[#111827] border border-[#1F2937] rounded-xl p-5">
                <div className="text-xs text-slate-400">Overall Box Office Hit Rate</div>
                <div className="mt-1.5 text-2xl font-display font-bold font-mono tabular-nums text-emerald-400">
                  {prep.successRatePct.toFixed(1)}%
                </div>
                <div className="mt-1 text-xs text-slate-400 font-mono tabular-nums">
                  {prep.successCount} profitable · {prep.unsuccessfulCount} below budget
                </div>
              </div>

              <div className="bg-[#111827] border border-[#1F2937] rounded-xl p-5">
                <div className="text-xs text-slate-400">Median Budget &amp; Revenue</div>
                <div className="mt-1.5 text-2xl font-display font-bold font-mono tabular-nums text-slate-50">
                  ${medianBudget.toFixed(1)}M
                </div>
                <div className="mt-1 text-xs text-amber-400 font-mono tabular-nums">
                  ${medianRevenue.toFixed(1)}M median box office
                </div>
              </div>

              <div className="bg-[#111827] border border-[#1F2937] rounded-xl p-5">
                <div className="text-xs text-slate-400">Random Forest Holdout Accuracy</div>
                <div className="mt-1.5 text-2xl font-display font-bold font-mono tabular-nums text-slate-50">
                  {(rfBundle.accuracy * 100).toFixed(1)}%
                </div>
                <div className="mt-1 text-xs text-slate-400 font-mono tabular-nums">
                  F1 {(rfBundle.f1 * 100).toFixed(1)}% · Zero leakage
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* Section 1: Interactive Film Success Predictor */}
        <section id="predictor" className="border-b border-[#1F2937]">
          <div className="max-w-[1280px] mx-auto px-6 py-16 space-y-8">
            <div className="flex flex-wrap items-end justify-between gap-4">
              <div>
                <div className="text-xs font-medium text-amber-400 mb-1">01. Live Inference</div>
                <h2 className="text-2xl lg:text-3xl font-display font-bold tracking-tight text-slate-50">
                  Film Success Predictor
                </h2>
                <p className="mt-2 text-sm text-slate-400 max-w-2xl">
                  Configure pre-release production parameters to compute live classification and
                  calibrated probability directly from the 65-tree Random Forest ensemble.
                </p>
              </div>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
              <div className="lg:col-span-7 bg-[#111827] border border-[#1F2937] rounded-xl p-6 space-y-6">
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-5">
                  <div>
                    <div className="flex justify-between text-xs mb-2">
                      <label htmlFor="pred-budget" className="text-slate-300 font-medium">
                        Production Budget
                      </label>
                      <span className="font-mono tabular-nums text-amber-400">${predBudget}M</span>
                    </div>
                    <input
                      id="pred-budget"
                      type="range"
                      min={1}
                      max={260}
                      step={1}
                      value={predBudget}
                      onChange={(e) => setPredBudget(Number(e.target.value))}
                      className="w-full accent-amber-500 cursor-pointer"
                    />
                  </div>

                  <div>
                    <div className="flex justify-between text-xs mb-2">
                      <label htmlFor="pred-pop" className="text-slate-300 font-medium">
                        Pre-Release Popularity
                      </label>
                      <span className="font-mono tabular-nums text-amber-400">{predPopularity}</span>
                    </div>
                    <input
                      id="pred-pop"
                      type="range"
                      min={2}
                      max={180}
                      step={1}
                      value={predPopularity}
                      onChange={(e) => setPredPopularity(Number(e.target.value))}
                      className="w-full accent-amber-500 cursor-pointer"
                    />
                  </div>

                  <div>
                    <div className="flex justify-between text-xs mb-2">
                      <label htmlFor="pred-runtime" className="text-slate-300 font-medium">
                        Runtime
                      </label>
                      <span className="font-mono tabular-nums text-amber-400">{predRuntime} min</span>
                    </div>
                    <input
                      id="pred-runtime"
                      type="range"
                      min={70}
                      max={200}
                      step={1}
                      value={predRuntime}
                      onChange={(e) => setPredRuntime(Number(e.target.value))}
                      className="w-full accent-amber-500 cursor-pointer"
                    />
                  </div>

                  <div>
                    <div className="flex justify-between text-xs mb-2">
                      <label htmlFor="pred-vote" className="text-slate-300 font-medium">
                        Expected Vote Average
                      </label>
                      <span className="font-mono tabular-nums text-amber-400">{predVote.toFixed(1)} / 10</span>
                    </div>
                    <input
                      id="pred-vote"
                      type="range"
                      min={3.0}
                      max={9.5}
                      step={0.1}
                      value={predVote}
                      onChange={(e) => setPredVote(Number(e.target.value))}
                      className="w-full accent-amber-500 cursor-pointer"
                    />
                  </div>
                </div>

                <div>
                  <div className="text-xs font-medium text-slate-300 mb-2.5">Genre Profile</div>
                  <div className="flex flex-wrap gap-2">
                    {allGenres.map((g) => {
                      const active = predGenres.includes(g);
                      return (
                        <button
                          key={g}
                          type="button"
                          onClick={() => togglePredGenre(g)}
                          className={`px-3 py-1.5 text-xs font-medium rounded-lg border transition-colors cursor-pointer whitespace-nowrap shrink-0 ${
                            active
                              ? 'bg-amber-500 text-slate-950 border-amber-500'
                              : 'bg-[#0B0F19] text-slate-300 border-[#1F2937] hover:border-slate-600'
                          }`}
                        >
                          {g}
                        </button>
                      );
                    })}
                  </div>
                </div>
              </div>

              <div className="lg:col-span-5 flex flex-col gap-5">
                <div
                  className={`rounded-xl border p-6 flex-1 flex flex-col justify-between ${
                    prediction.predictedSuccess
                      ? 'bg-emerald-500/10 border-emerald-500/40'
                      : 'bg-red-500/10 border-red-500/40'
                  }`}
                >
                  <div>
                    <div className="text-xs text-slate-300">Model Verdict</div>
                    <h3
                      className={`mt-1 text-2xl font-display font-bold ${
                        prediction.predictedSuccess ? 'text-emerald-400' : 'text-red-400'
                      }`}
                    >
                      {prediction.predictedSuccess ? 'Successful (Revenue > Budget)' : 'Unsuccessful (Below Break-Even)'}
                    </h3>
                    <p className="mt-1.5 text-xs text-slate-300 leading-relaxed">
                      {prediction.predictedSuccess
                        ? 'Estimated theatrical performance clears production budget based on historical genre and buzz patterns.'
                        : 'Projected return sits below break-even budget threshold under current engagement parameters.'}
                    </p>
                  </div>

                  <div className="mt-6 space-y-2.5">
                    <div className="flex justify-between text-xs font-mono tabular-nums">
                      <span className="text-emerald-300">
                        Success Probability: {(prediction.probSuccess * 100).toFixed(1)}%
                      </span>
                      <span className="text-red-300">
                        Downside Risk: {(prediction.probFail * 100).toFixed(1)}%
                      </span>
                    </div>
                    <div className="h-3 w-full bg-[#0B0F19] rounded-full overflow-hidden flex">
                      <div
                        className="h-full bg-emerald-500 transition-all duration-200"
                        style={{ width: `${prediction.probSuccess * 100}%` }}
                      />
                      <div
                        className="h-full bg-red-500 transition-all duration-200"
                        style={{ width: `${prediction.probFail * 100}%` }}
                      />
                    </div>
                  </div>
                </div>

                <div className="bg-[#111827] border border-[#1F2937] rounded-xl p-5">
                  <div className="flex items-center justify-between text-xs mb-3">
                    <span className="font-semibold text-slate-200">
                      {predGenres[0] ?? 'All'} Benchmark Peers
                    </span>
                    <span className="text-slate-400 font-mono tabular-nums">{genrePeers.length} films</span>
                  </div>
                  <div className="grid grid-cols-3 gap-3 text-xs">
                    <div>
                      <div className="text-slate-400">Peer Hit Rate</div>
                      <div className="mt-1 text-base font-mono font-semibold tabular-nums text-slate-100">
                        {(
                          (genrePeers.filter((m) => m.success === 1).length /
                            Math.max(1, genrePeers.length)) *
                          100
                        ).toFixed(1)}
                        %
                      </div>
                    </div>
                    <div>
                      <div className="text-slate-400">Avg Popularity</div>
                      <div className="mt-1 text-base font-mono font-semibold tabular-nums text-slate-100">
                        {(
                          genrePeers.reduce((s, m) => s + m.popularity, 0) /
                          Math.max(1, genrePeers.length)
                        ).toFixed(1)}
                      </div>
                    </div>
                    <div>
                      <div className="text-slate-400">Avg Vote</div>
                      <div className="mt-1 text-base font-mono font-semibold tabular-nums text-slate-100">
                        {(
                          genrePeers.reduce((s, m) => s + m.voteAverage, 0) /
                          Math.max(1, genrePeers.length)
                        ).toFixed(1)}
                      </div>
                    </div>
                  </div>
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* Section 2: Exploratory Data Analysis & Interactive Film Catalog */}
        <section id="explorer" className="border-b border-[#1F2937]">
          <div className="max-w-[1280px] mx-auto px-6 py-16 space-y-8">
            <div className="flex flex-wrap items-end justify-between gap-6">
              <div>
                <div className="text-xs font-medium text-amber-400 mb-1">02. Exploratory Data Analysis</div>
                <h2 className="text-2xl lg:text-3xl font-display font-bold tracking-tight text-slate-50">
                  Market Signals &amp; Dataset Explorer
                </h2>
                <p className="mt-2 text-sm text-slate-400 max-w-2xl">
                  Filter by genre, minimum audience rating, or title to inspect box office
                  distributions, genre hit rates, and feature correlations.
                </p>
              </div>

              <div className="flex items-center gap-2">
                <input
                  ref={fileInputRef}
                  type="file"
                  accept=".csv"
                  onChange={handleFileUpload}
                  className="hidden"
                />
                <button
                  type="button"
                  onClick={() => fileInputRef.current?.click()}
                  className="inline-flex items-center gap-2 px-3.5 py-2 text-xs font-medium bg-[#111827] hover:bg-[#1E293B] border border-[#1F2937] rounded-lg text-slate-200 transition-colors cursor-pointer whitespace-nowrap shrink-0"
                >
                  <Upload className="w-3.5 h-3.5" />
                  <span>Load Custom CSV ({datasetLabel})</span>
                </button>
                {datasetLabel !== 'movies.csv' && (
                  <button
                    type="button"
                    onClick={resetToDefaultDataset}
                    className="p-2 bg-[#111827] hover:bg-[#1E293B] border border-[#1F2937] rounded-lg text-slate-300 cursor-pointer"
                    title="Reset to default movies.csv"
                  >
                    <RotateCcw className="w-4 h-4" />
                  </button>
                )}
              </div>
            </div>

            {uploadError && (
              <div className="bg-red-500/10 border border-red-500/30 rounded-lg px-4 py-3 text-xs text-red-300">
                {uploadError}
              </div>
            )}

            {/* Filter Toolbar */}
            <div className="bg-[#111827] border border-[#1F2937] rounded-xl p-4 grid grid-cols-1 md:grid-cols-12 gap-4 items-center">
              <div className="md:col-span-4 relative">
                <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
                <input
                  type="text"
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  placeholder="Search film title or genre..."
                  className="w-full bg-[#0B0F19] border border-[#1F2937] rounded-lg pl-9 pr-3 py-2 text-xs text-slate-100 placeholder:text-slate-500 focus:outline-none focus:border-amber-500"
                />
              </div>

              <div className="md:col-span-3">
                <select
                  aria-label="Filter by Genre"
                  value={selectedGenre}
                  onChange={(e) => setSelectedGenre(e.target.value)}
                  className="w-full bg-[#0B0F19] border border-[#1F2937] rounded-lg px-3 py-2 text-xs text-slate-100 focus:outline-none focus:border-amber-500"
                >
                  <option value="All">All Genres ({movies.length})</option>
                  {allGenres.map((g) => (
                    <option key={g} value={g}>
                      {g}
                    </option>
                  ))}
                </select>
              </div>

              <div className="md:col-span-3 flex items-center gap-3">
                <label htmlFor="explorer-min-vote" className="text-xs text-slate-300 whitespace-nowrap">
                  Min Vote:
                </label>
                <input
                  id="explorer-min-vote"
                  type="range"
                  min={3.0}
                  max={8.5}
                  step={0.1}
                  value={minVote}
                  onChange={(e) => setMinVote(Number(e.target.value))}
                  className="flex-1 accent-amber-500 cursor-pointer"
                />
                <span className="font-mono tabular-nums text-xs text-amber-400 w-7 text-right">
                  {minVote.toFixed(1)}
                </span>
              </div>

              <div className="md:col-span-2 text-right text-xs font-mono tabular-nums text-slate-300">
                {filteredMovies.length} films · {hitRate.toFixed(1)}% hits
              </div>
            </div>

            <EdaCharts movies={filteredMovies} />

            {/* Data Preparation & Summary Statistics */}
            <div className="grid grid-cols-1 xl:grid-cols-12 gap-6">
              <div className="xl:col-span-5 bg-[#111827] border border-[#1F2937] rounded-xl p-5">
                <h3 className="text-sm font-semibold text-slate-100 mb-1">Data Preparation Audit</h3>
                <p className="text-xs text-slate-400 mb-4">
                  Zero-financial filtering, median imputation, and target construction
                </p>
                <table className="w-full text-xs">
                  <tbody className="divide-y divide-[#1F2937]">
                    <tr className="h-9">
                      <td className="text-slate-300">Raw Records Loaded</td>
                      <td className="text-right font-mono tabular-nums text-slate-100">{prep.rawRows}</td>
                    </tr>
                    <tr className="h-9">
                      <td className="text-slate-300">Dropped Missing Core Fields</td>
                      <td className="text-right font-mono tabular-nums text-slate-300">{prep.droppedMissingCore}</td>
                    </tr>
                    <tr className="h-9">
                      <td className="text-slate-300">Removed Zero Budget / Revenue</td>
                      <td className="text-right font-mono tabular-nums text-amber-400">{prep.removedZeroFinancial}</td>
                    </tr>
                    <tr className="h-9">
                      <td className="text-slate-300">Imputed Runtime / Vote Avg</td>
                      <td className="text-right font-mono tabular-nums text-slate-300">
                        {prep.imputedRuntime} / {prep.imputedVoteAverage}
                      </td>
                    </tr>
                    <tr className="h-9 font-semibold">
                      <td className="text-emerald-400">Clean Analytic Dataset</td>
                      <td className="text-right font-mono tabular-nums text-emerald-400">{prep.cleanRows}</td>
                    </tr>
                  </tbody>
                </table>
              </div>

              <div className="xl:col-span-7 bg-[#111827] border border-[#1F2937] rounded-xl p-5 overflow-x-auto">
                <h3 className="text-sm font-semibold text-slate-100 mb-1">Summary Statistics</h3>
                <p className="text-xs text-slate-400 mb-4">
                  Descriptive spread across {filteredMovies.length} filtered films
                </p>
                <table className="w-full text-xs min-w-[500px]">
                  <thead>
                    <tr className="border-b border-[#1F2937] text-slate-400">
                      <th className="py-2 text-left font-medium">Metric</th>
                      <th className="py-2 text-right font-medium">Mean</th>
                      <th className="py-2 text-right font-medium">Std Dev</th>
                      <th className="py-2 text-right font-medium">Min</th>
                      <th className="py-2 text-right font-medium">Median</th>
                      <th className="py-2 text-right font-medium">Max</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#1F2937] font-mono tabular-nums">
                    {summaryStats.map((row) => (
                      <tr key={row.label} className="h-9 hover:bg-[#1E293B]/40">
                        <td className="font-sans text-slate-200 font-medium">{row.label}</td>
                        <td className="text-right text-slate-200">{row.mean.toFixed(2)}</td>
                        <td className="text-right text-slate-400">{row.std.toFixed(2)}</td>
                        <td className="text-right text-slate-400">{row.min.toFixed(2)}</td>
                        <td className="text-right text-slate-100">{row.median.toFixed(2)}</td>
                        <td className="text-right text-slate-300">{row.max.toFixed(2)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            {/* Film Catalog Table */}
            <div className="bg-[#111827] border border-[#1F2937] rounded-xl p-5 overflow-x-auto">
              <div className="flex items-center justify-between mb-4">
                <div>
                  <h3 className="text-sm font-semibold text-slate-100">Film Records</h3>
                  <p className="text-xs text-slate-400">Showing top 10 matching films</p>
                </div>
              </div>
              {filteredMovies.length === 0 ? (
                <div className="py-8 text-center text-sm text-slate-400">
                  No films match your active search and filter criteria.
                </div>
              ) : (
                <table className="w-full text-xs min-w-[720px]">
                  <thead>
                    <tr className="border-b border-[#1F2937] text-slate-400">
                      <th className="py-2.5 text-left font-medium">Title</th>
                      <th className="py-2.5 text-left font-medium">Genres</th>
                      <th className="py-2.5 text-right font-medium">Budget</th>
                      <th className="py-2.5 text-right font-medium">Revenue</th>
                      <th className="py-2.5 text-right font-medium">Popularity</th>
                      <th className="py-2.5 text-right font-medium">Runtime</th>
                      <th className="py-2.5 text-right font-medium">Vote Avg</th>
                      <th className="py-2.5 text-right font-medium">Outcome</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#1F2937]">
                    {filteredMovies.slice(0, 10).map((m) => (
                      <tr key={m.id} className="h-10 hover:bg-[#1E293B]/40">
                        <td className="font-medium text-slate-100 pr-3">{m.title}</td>
                        <td className="text-slate-400 pr-3">{m.genresClean}</td>
                        <td className="text-right font-mono tabular-nums text-slate-300">
                          ${m.budgetMillions.toFixed(1)}M
                        </td>
                        <td className="text-right font-mono tabular-nums text-slate-200">
                          ${m.revenueMillions.toFixed(1)}M
                        </td>
                        <td className="text-right font-mono tabular-nums text-slate-300">
                          {m.popularity.toFixed(1)}
                        </td>
                        <td className="text-right font-mono tabular-nums text-slate-300">{m.runtime}m</td>
                        <td className="text-right font-mono tabular-nums text-slate-200">
                          {m.voteAverage.toFixed(1)}
                        </td>
                        <td className="text-right">
                          <span
                            className={`font-medium ${
                              m.success === 1 ? 'text-emerald-400' : 'text-red-400'
                            }`}
                          >
                            {m.success === 1 ? 'Successful' : 'Unsuccessful'}
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </div>
          </div>
        </section>

        {/* Section 3: Statistical Testing */}
        <section id="statistics" className="border-b border-[#1F2937]">
          <div className="max-w-[1280px] mx-auto px-6 py-16 space-y-8">
            <div>
              <div className="text-xs font-medium text-amber-400 mb-1">03. Inferential Validation</div>
              <h2 className="text-2xl lg:text-3xl font-display font-bold tracking-tight text-slate-50">
                Statistical Hypothesis Testing
              </h2>
              <p className="mt-2 text-sm text-slate-400 max-w-2xl">
                Welch&apos;s two-sample T-tests and Chi-Square independence tests evaluating empirical
                differences between profitable and underperforming releases at α = 0.05.
              </p>
            </div>

            <div className="bg-[#111827] border border-[#1F2937] rounded-xl p-5 overflow-x-auto">
              <h3 className="text-sm font-semibold text-slate-100 mb-1">
                Independent Two-Sample Welch&apos;s T-Tests
              </h3>
              <p className="text-xs text-slate-400 mb-4">
                H₀: Equal population means between Successful and Unsuccessful films · H₁: Significant mean shift
              </p>

              {statReport.tTests.length === 0 ? (
                <p className="text-sm text-slate-400">
                  Both Successful and Unsuccessful groups require at least 2 filtered films to compute T-tests.
                </p>
              ) : (
                <table className="w-full text-xs min-w-[640px]">
                  <thead>
                    <tr className="border-b border-[#1F2937] text-slate-400">
                      <th className="py-2.5 text-left font-medium">Feature</th>
                      <th className="py-2.5 text-right font-medium">Mean (Successful)</th>
                      <th className="py-2.5 text-right font-medium">Mean (Unsuccessful)</th>
                      <th className="py-2.5 text-right font-medium">T-Statistic</th>
                      <th className="py-2.5 text-right font-medium">P-Value</th>
                      <th className="py-2.5 text-right font-medium">Conclusion (α = 0.05)</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#1F2937]">
                    {statReport.tTests.map((t) => (
                      <tr key={t.feature} className="h-10 hover:bg-[#1E293B]/40">
                        <td className="font-medium text-slate-100">{t.feature}</td>
                        <td className="text-right font-mono tabular-nums text-emerald-400">
                          {t.meanSuccess.toFixed(2)}
                        </td>
                        <td className="text-right font-mono tabular-nums text-red-400">
                          {t.meanFail.toFixed(2)}
                        </td>
                        <td className="text-right font-mono tabular-nums text-slate-200">
                          {t.tStat.toFixed(4)}
                        </td>
                        <td className="text-right font-mono tabular-nums text-slate-200">
                          {t.pValue < 0.0001 ? t.pValue.toExponential(3) : t.pValue.toFixed(4)}
                        </td>
                        <td className="text-right">
                          <span className={t.significant ? 'text-emerald-400 font-medium' : 'text-slate-400'}>
                            {t.significant ? 'Reject H₀ (Significant)' : 'Fail to Reject H₀'}
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </div>

            <div className="grid grid-cols-1 xl:grid-cols-2 gap-6">
              {[statReport.chiGenre, statReport.chiVote].map((chi, idx) => (
                <div key={idx} className="bg-[#111827] border border-[#1F2937] rounded-xl p-5">
                  {chi ? (
                    <>
                      <h3 className="text-sm font-semibold text-slate-100">{chi.name}</h3>
                      <p className="text-xs text-slate-400 mt-1">H₀: {chi.h0}</p>
                      <p className="text-xs text-slate-400">H₁: {chi.h1}</p>

                      <div className="mt-4 flex flex-wrap items-center gap-6 text-xs border-y border-[#1F2937] py-3 font-mono tabular-nums">
                        <span>χ² = {chi.chi2.toFixed(4)}</span>
                        <span>DoF = {chi.dof}</span>
                        <span>p = {chi.pValue < 0.0001 ? chi.pValue.toExponential(3) : chi.pValue.toFixed(4)}</span>
                        <span
                          className={
                            chi.significant
                              ? 'text-emerald-400 font-sans font-semibold'
                              : 'text-amber-400 font-sans font-semibold'
                          }
                        >
                          {chi.significant ? 'Reject H₀ (Significant)' : 'Fail to Reject H₀'}
                        </span>
                      </div>

                      <div className="mt-4 overflow-x-auto">
                        <table className="w-full text-xs">
                          <thead>
                            <tr className="border-b border-[#1F2937] text-slate-400">
                              <th className="py-2 text-left font-medium">Category</th>
                              <th className="py-2 text-right font-medium">Unsuccessful</th>
                              <th className="py-2 text-right font-medium">Successful</th>
                              <th className="py-2 text-right font-medium">Hit Rate</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-[#1F2937] font-mono tabular-nums">
                            {chi.rows.map((r) => (
                              <tr key={r.label} className="h-8">
                                <td className="font-sans text-slate-200">{r.label}</td>
                                <td className="text-right text-red-400">{r.unsuccessful}</td>
                                <td className="text-right text-emerald-400">{r.successful}</td>
                                <td className="text-right text-slate-200">{r.hitRate.toFixed(1)}%</td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </>
                  ) : (
                    <p className="text-sm text-slate-400">
                      Insufficient category sample sizes under current filters for Chi-Square calculation.
                    </p>
                  )}
                </div>
              ))}
            </div>
          </div>
        </section>

        {/* Section 4: Machine Learning Performance */}
        <section id="model" className="border-b border-[#1F2937]">
          <div className="max-w-[1280px] mx-auto px-6 py-16 space-y-8">
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-center">
              <div className="lg:col-span-7 space-y-3">
                <div className="text-xs font-medium text-amber-400">04. Supervised Machine Learning</div>
                <h2 className="text-2xl lg:text-3xl font-display font-bold tracking-tight text-slate-50">
                  Random Forest Classifier Evaluation
                </h2>
                <p className="text-sm text-slate-300 leading-relaxed max-w-2xl">
                  Trained on an 80/20 stratified holdout split ({rfBundle.trainSize} train /{' '}
                  {rfBundle.testSize} test films) using strictly pre-release attributes (`budget`,
                  `log_budget`, `popularity`, `runtime`, `vote_average`, `genre_count`, and one-hot
                  genres). Revenue and ROI are completely excluded to eliminate target leakage.
                </p>

                <div className="pt-2 grid grid-cols-2 sm:grid-cols-4 gap-3">
                  <div className="bg-[#111827] border border-[#1F2937] rounded-xl p-4">
                    <div className="text-xs text-slate-400">Accuracy</div>
                    <div className="mt-1 text-xl font-display font-bold font-mono tabular-nums text-slate-50">
                      {(rfBundle.accuracy * 100).toFixed(1)}%
                    </div>
                  </div>
                  <div className="bg-[#111827] border border-[#1F2937] rounded-xl p-4">
                    <div className="text-xs text-slate-400">Precision</div>
                    <div className="mt-1 text-xl font-display font-bold font-mono tabular-nums text-emerald-400">
                      {(rfBundle.precision * 100).toFixed(1)}%
                    </div>
                  </div>
                  <div className="bg-[#111827] border border-[#1F2937] rounded-xl p-4">
                    <div className="text-xs text-slate-400">Recall</div>
                    <div className="mt-1 text-xl font-display font-bold font-mono tabular-nums text-amber-400">
                      {(rfBundle.recall * 100).toFixed(1)}%
                    </div>
                  </div>
                  <div className="bg-[#111827] border border-[#1F2937] rounded-xl p-4">
                    <div className="text-xs text-slate-400">F1 Score</div>
                    <div className="mt-1 text-xl font-display font-bold font-mono tabular-nums text-blue-400">
                      {(rfBundle.f1 * 100).toFixed(1)}%
                    </div>
                  </div>
                </div>
              </div>

              <div className="lg:col-span-5">
                <div className="rounded-xl overflow-hidden border border-[#1F2937] bg-[#111827] aspect-[4/3]">
                  <img
                    src="/src/assets/images/studio_projection_booth.jpg"
                    alt="Film post-production and analytics workstation"
                    referrerPolicy="no-referrer"
                    className="w-full h-full object-cover"
                  />
                </div>
              </div>
            </div>

            <div className="grid grid-cols-1 xl:grid-cols-12 gap-6">
              <div className="xl:col-span-5 bg-[#111827] border border-[#1F2937] rounded-xl p-5">
                <h3 className="text-sm font-semibold text-slate-100 mb-1">Confusion Matrix</h3>
                <p className="text-xs text-slate-400 mb-4">Holdout test predictions vs. ground truth</p>

                <div className="grid grid-cols-3 gap-2 text-xs items-center">
                  <div />
                  <div className="text-center text-slate-400 font-medium">Pred: Unsuccessful</div>
                  <div className="text-center text-slate-400 font-medium">Pred: Successful</div>

                  <div className="text-right pr-2 text-slate-400 font-medium">Actual: Unsuccessful</div>
                  <div className="bg-emerald-500/15 border border-emerald-500/30 rounded-lg p-5 text-center">
                    <div className="text-2xl font-mono font-bold tabular-nums text-emerald-300">
                      {rfBundle.confusionMatrix[0][0]}
                    </div>
                    <div className="text-[11px] text-slate-400 mt-1">True Negative</div>
                  </div>
                  <div className="bg-red-500/10 border border-red-500/25 rounded-lg p-5 text-center">
                    <div className="text-2xl font-mono font-bold tabular-nums text-red-300">
                      {rfBundle.confusionMatrix[0][1]}
                    </div>
                    <div className="text-[11px] text-slate-400 mt-1">False Positive</div>
                  </div>

                  <div className="text-right pr-2 text-slate-400 font-medium">Actual: Successful</div>
                  <div className="bg-red-500/10 border border-red-500/25 rounded-lg p-5 text-center">
                    <div className="text-2xl font-mono font-bold tabular-nums text-red-300">
                      {rfBundle.confusionMatrix[1][0]}
                    </div>
                    <div className="text-[11px] text-slate-400 mt-1">False Negative</div>
                  </div>
                  <div className="bg-emerald-500/15 border border-emerald-500/30 rounded-lg p-5 text-center">
                    <div className="text-2xl font-mono font-bold tabular-nums text-emerald-300">
                      {rfBundle.confusionMatrix[1][1]}
                    </div>
                    <div className="text-[11px] text-slate-400 mt-1">True Positive</div>
                  </div>
                </div>
              </div>

              <div className="xl:col-span-7 bg-[#111827] border border-[#1F2937] rounded-xl p-5">
                <h3 className="text-sm font-semibold text-slate-100 mb-1">Feature Importance (Gini Reduction)</h3>
                <p className="text-xs text-slate-400 mb-4">Relative contribution of pre-release signals</p>
                <div className="space-y-2.5">
                  {rfBundle.featureImportances.slice(0, 10).map((fi) => {
                    const topImp = rfBundle.featureImportances[0]?.importance || 1;
                    return (
                      <div key={fi.feature} className="grid grid-cols-[150px_1fr_56px] items-center gap-3 text-xs">
                        <span className="text-slate-200 truncate">{fi.displayName}</span>
                        <div className="h-2.5 bg-[#0B0F19] rounded-sm overflow-hidden">
                          <div
                            className="h-full bg-amber-500 rounded-sm"
                            style={{ width: `${(fi.importance / topImp) * 100}%` }}
                          />
                        </div>
                        <span className="text-right font-mono tabular-nums text-slate-300">
                          {(fi.importance * 100).toFixed(1)}%
                        </span>
                      </div>
                    );
                  })}
                </div>
              </div>
            </div>
          </div>
        </section>
        {/* Section 5: Google Drive Workspace */}
        <GoogleDriveWorkspace
          filteredMovies={filteredMovies}
          currentPredictionSummary={{
            budgetMillions: predBudget,
            popularity: predPopularity,
            runtime: predRuntime,
            voteAverage: predVote,
            genres: predGenres,
            predictedSuccess: prediction.predictedSuccess,
            probSuccess: prediction.probSuccess,
            modelAccuracy: rfBundle.accuracy,
          }}
          onLoadCsvFromDrive={handleLoadFromDrive}
        />
      </main>

      {/* Quiet Footer */}
      <footer className="bg-[#0B0F19] border-t border-[#1F2937]">
        <div className="max-w-[1280px] mx-auto px-6 py-8 flex flex-wrap items-center justify-between gap-4 text-xs text-slate-400">
          <div className="flex items-center gap-2">
            <Film className="w-4 h-4 text-amber-400" />
            <span className="font-display font-semibold text-slate-200">MovieIQ</span>
            <span>·</span>
            <span>Predictive Analytics on Film Success</span>
          </div>

          <div className="flex flex-wrap items-center gap-6">
            <a href="#predictor" className="hover:text-slate-200 transition-colors">
              Predictor
            </a>
            <a href="#explorer" className="hover:text-slate-200 transition-colors">
              Explorer
            </a>
            <a href="#statistics" className="hover:text-slate-200 transition-colors">
              Statistics
            </a>
            <a href="#model" className="hover:text-slate-200 transition-colors">
              Model
            </a>
            <a href="#drive" className="hover:text-slate-200 transition-colors">
              Drive
            </a>
            <button
              type="button"
              onClick={() => setShowPythonModal(true)}
              className="text-amber-400 hover:text-amber-300 font-medium transition-colors cursor-pointer"
            >
              Download Streamlit / Python Files
            </button>
          </div>
        </div>
      </footer>

      {/* Modal for inspecting/downloading Python + Streamlit source files */}
      {showPythonModal && (
        <div className="fixed inset-0 z-50 bg-black/75 backdrop-blur-sm flex items-center justify-center p-4">
          <div className="bg-[#0B0F19] border border-[#1F2937] rounded-xl w-full max-w-5xl max-h-[90vh] flex flex-col overflow-hidden">
            <div className="px-5 py-4 border-b border-[#1F2937] flex items-center justify-between">
              <div>
                <h3 className="text-sm font-display font-semibold text-slate-100">
                  MovieIQ Python &amp; Streamlit Source Files
                </h3>
                <p className="text-xs text-slate-400">
                  Download files to run locally in VS Code or deploy to Streamlit Community Cloud
                </p>
              </div>
              <button
                type="button"
                onClick={() => setShowPythonModal(false)}
                className="p-1.5 text-slate-400 hover:text-white cursor-pointer"
                aria-label="Close modal"
              >
                <X className="w-5 h-5" />
              </button>
            </div>
            <div className="p-5 overflow-y-auto">
              <CodeExportView />
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
