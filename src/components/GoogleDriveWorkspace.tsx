import React, { useCallback, useEffect, useState } from 'react';
import { User } from 'firebase/auth';
import {
  AlertTriangle,
  CheckCircle2,
  ExternalLink,
  FileSpreadsheet,
  Folder,
  FileText,
  HardDrive,
  LogOut,
  RefreshCw,
  Search,
  Trash2,
  UploadCloud,
} from 'lucide-react';
import { clearAccessToken, googleSignIn, initAuth, logout } from '../lib/googleAuth';
import {
  deleteDriveFile,
  downloadDriveCsvContent,
  DriveFileItem,
  DriveUnauthorizedError,
  listDriveFiles,
  updateDriveFileContent,
  uploadFileToDrive,
} from '../lib/googleDriveApi';
import { CleanMovie } from '../lib/movieiqEngine';

interface GoogleDriveWorkspaceProps {
  filteredMovies: CleanMovie[];
  currentPredictionSummary: {
    budgetMillions: number;
    popularity: number;
    runtime: number;
    voteAverage: number;
    genres: string[];
    predictedSuccess: boolean;
    probSuccess: number;
    modelAccuracy: number;
  };
  onLoadCsvFromDrive: (csvText: string, filename: string) => void;
}

type ConfirmAction =
  | { type: 'delete'; file: DriveFileItem }
  | { type: 'overwrite'; existingFile: DriveFileItem; newContent: string; mimeType: string };

function GoogleSignInButton({
  onClick,
  disabled,
  label = 'Sign in with Google',
}: {
  onClick: () => void;
  disabled?: boolean;
  label?: string;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      disabled={disabled}
      className="gsi-material-button"
    >
      <div className="gsi-material-button-state" />
      <div className="gsi-material-button-content-wrapper">
        <div className="gsi-material-button-icon">
          <svg
            version="1.1"
            xmlns="http://www.w3.org/2000/svg"
            viewBox="0 0 48 48"
            style={{ display: 'block' }}
          >
            <path
              fill="#EA4335"
              d="M24 9.5c3.54 0 6.71 1.22 9.21 3.6l6.85-6.85C35.9 2.38 30.47 0 24 0 14.62 0 6.51 5.38 2.56 13.22l7.98 6.19C12.43 13.72 17.74 9.5 24 9.5z"
            />
            <path
              fill="#4285F4"
              d="M46.98 24.55c0-1.57-.15-3.09-.38-4.55H24v9.02h12.94c-.58 2.96-2.26 5.48-4.78 7.18l7.73 6c4.51-4.18 7.09-10.36 7.09-17.65z"
            />
            <path
              fill="#FBBC05"
              d="M10.53 28.59c-.48-1.45-.76-2.99-.76-4.59s.27-3.14.76-4.59l-7.98-6.19C.92 16.46 0 20.12 0 24c0 3.88.92 7.54 2.56 10.78l7.97-6.19z"
            />
            <path
              fill="#34A853"
              d="M24 48c6.48 0 11.93-2.13 15.89-5.81l-7.73-6c-2.15 1.45-4.92 2.3-8.16 2.3-6.26 0-11.57-4.22-13.47-9.91l-7.98 6.19C6.51 42.62 14.62 48 24 48z"
            />
            <path fill="none" d="M0 0h48v48H0z" />
          </svg>
        </div>
        <span className="gsi-material-button-contents">{label}</span>
        <span style={{ display: 'none' }}>{label}</span>
      </div>
    </button>
  );
}

function formatBytes(sizeStr?: string): string {
  if (!sizeStr) return '—';
  const bytes = Number(sizeStr);
  if (!Number.isFinite(bytes) || bytes <= 0) return '—';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function formatModifiedDate(iso?: string): string {
  if (!iso) return '—';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return '—';
  return d.toLocaleDateString(undefined, { month: 'short', day: 'numeric', year: 'numeric' });
}

function isDatasetFile(file: DriveFileItem): boolean {
  return (
    file.mimeType === 'text/csv' ||
    file.mimeType === 'application/vnd.google-apps.spreadsheet' ||
    file.name.toLowerCase().endsWith('.csv')
  );
}

function buildFilteredCsv(movies: CleanMovie[]): string {
  const header = 'budget,revenue,popularity,runtime,vote_average,title,genres';
  const lines = movies.map((m) => {
    const safeTitle = `"${m.title.replace(/"/g, '""')}"`;
    const safeGenres = `"${m.genresClean.replace(/"/g, '""')}"`;
    return `${m.budget},${m.revenue},${m.popularity},${m.runtime},${m.voteAverage},${safeTitle},${safeGenres}`;
  });
  return [header, ...lines].join('\n');
}

export const GoogleDriveWorkspace: React.FC<GoogleDriveWorkspaceProps> = ({
  filteredMovies,
  currentPredictionSummary,
  onLoadCsvFromDrive,
}) => {
  const [isCheckingAuth, setIsCheckingAuth] = useState(true);
  const [needsAuth, setNeedsAuth] = useState(true);
  const [user, setUser] = useState<User | null>(null);
  const [token, setToken] = useState<string | null>(null);
  const [isLoggingIn, setIsLoggingIn] = useState(false);
  const [authNotice, setAuthNotice] = useState<string | null>(null);

  const [files, setFiles] = useState<DriveFileItem[]>([]);
  const [isLoadingFiles, setIsLoadingFiles] = useState(false);
  const [driveError, setDriveError] = useState<string | null>(null);
  const [driveStatus, setDriveStatus] = useState<string | null>(null);
  const [filterMode, setFilterMode] = useState<'all' | 'datasets' | 'folders'>('datasets');
  const [searchTerm, setSearchTerm] = useState('');
  const [busyFileId, setBusyFileId] = useState<string | null>(null);
  const [isUploading, setIsUploading] = useState(false);
  const [confirmAction, setConfirmAction] = useState<ConfirmAction | null>(null);

  useEffect(() => {
    const unsubscribe = initAuth(
      (signedInUser, accessToken) => {
        setUser(signedInUser);
        setToken(accessToken);
        setNeedsAuth(false);
        setIsCheckingAuth(false);
      },
      () => {
        setUser(null);
        setToken(null);
        setNeedsAuth(true);
        setIsCheckingAuth(false);
      }
    );
    return unsubscribe;
  }, []);

  const fetchFiles = useCallback(
    async (activeToken: string, mode = filterMode, query = searchTerm) => {
      setIsLoadingFiles(true);
      setDriveError(null);
      try {
        const items = await listDriveFiles(activeToken, {
          filter: mode,
          query,
          pageSize: 25,
        });
        setFiles(items);
      } catch (err) {
        if (err instanceof DriveUnauthorizedError) {
          clearAccessToken();
          setToken(null);
          setNeedsAuth(true);
          setAuthNotice('Your Google Drive session expired. Please sign in again to continue.');
        } else {
          setDriveError(err instanceof Error ? err.message : 'Unable to fetch Google Drive files.');
        }
      } finally {
        setIsLoadingFiles(false);
      }
    },
    [filterMode, searchTerm]
  );

  useEffect(() => {
    if (!needsAuth && token) {
      fetchFiles(token, filterMode, searchTerm);
    }
  }, [needsAuth, token, filterMode]); // eslint-disable-line react-hooks/exhaustive-deps

  const handleLogin = async () => {
    setIsLoggingIn(true);
    setAuthNotice(null);
    try {
      const result = await googleSignIn();
      setUser(result.user);
      setToken(result.accessToken);
      setNeedsAuth(false);
      await fetchFiles(result.accessToken, filterMode, searchTerm);
    } catch (err) {
      console.error('Google Sign-In failed:', err);
      setAuthNotice('Sign-in was cancelled or blocked. Allow pop-ups and grant Drive access to continue.');
    } finally {
      setIsLoggingIn(false);
    }
  };

  const handleSignOut = async () => {
    await logout();
    setUser(null);
    setToken(null);
    setFiles([]);
    setDriveStatus(null);
    setDriveError(null);
    setNeedsAuth(true);
  };

  const handleLoadDataset = async (file: DriveFileItem) => {
    if (!token) return;
    setBusyFileId(file.id);
    setDriveError(null);
    setDriveStatus(null);
    try {
      const csvText = await downloadDriveCsvContent(token, file);
      onLoadCsvFromDrive(csvText, file.name);
      setDriveStatus(`Loaded "${file.name}" from Google Drive into MovieIQ.`);
    } catch (err) {
      if (err instanceof DriveUnauthorizedError) {
        clearAccessToken();
        setToken(null);
        setNeedsAuth(true);
        setAuthNotice('Session expired. Please sign in again to load files from Drive.');
      } else {
        setDriveError(
          err instanceof Error ? err.message : `Failed to load "${file.name}" into MovieIQ.`
        );
      }
    } finally {
      setBusyFileId(null);
    }
  };

  const saveOrConfirmOverwrite = async (filename: string, mimeType: string, content: string) => {
    if (!token) return;
    const existing = files.find((f) => f.name.toLowerCase() === filename.toLowerCase());
    if (existing) {
      setConfirmAction({
        type: 'overwrite',
        existingFile: existing,
        newContent: content,
        mimeType,
      });
      return;
    }

    setIsUploading(true);
    setDriveError(null);
    setDriveStatus(null);
    try {
      await uploadFileToDrive(token, { name: filename, mimeType, content });
      setDriveStatus(`Saved "${filename}" to your Google Drive.`);
      await fetchFiles(token, filterMode, searchTerm);
    } catch (err) {
      if (err instanceof DriveUnauthorizedError) {
        clearAccessToken();
        setToken(null);
        setNeedsAuth(true);
        setAuthNotice('Session expired. Please sign in again.');
      } else {
        setDriveError(err instanceof Error ? err.message : 'Failed to upload file to Google Drive.');
      }
    } finally {
      setIsUploading(false);
    }
  };

  const handleSaveFilteredDataset = async () => {
    if (filteredMovies.length === 0) {
      setDriveError('No filtered movies available to export.');
      return;
    }
    const csvContent = buildFilteredCsv(filteredMovies);
    await saveOrConfirmOverwrite('movieiq_filtered_movies.csv', 'text/csv', csvContent);
  };

  const handleSavePredictionReport = async () => {
    const reportPayload = {
      generatedAt: new Date().toISOString(),
      application: 'MovieIQ – Predictive Analytics on Film Success',
      prediction: {
        verdict: currentPredictionSummary.predictedSuccess ? 'Successful' : 'Unsuccessful',
        successProbabilityPct: Number((currentPredictionSummary.probSuccess * 100).toFixed(2)),
        inputs: {
          budgetMillions: currentPredictionSummary.budgetMillions,
          popularity: currentPredictionSummary.popularity,
          runtimeMinutes: currentPredictionSummary.runtime,
          voteAverage: currentPredictionSummary.voteAverage,
          genres: currentPredictionSummary.genres,
        },
      },
      modelHoldoutAccuracyPct: Number((currentPredictionSummary.modelAccuracy * 100).toFixed(2)),
    };
    const stamp = new Date().toISOString().slice(0, 10);
    await saveOrConfirmOverwrite(
      `movieiq_prediction_report_${stamp}.json`,
      'application/json',
      JSON.stringify(reportPayload, null, 2)
    );
  };

  const executeConfirmedAction = async () => {
    if (!confirmAction || !token) return;
    const action = confirmAction;
    setConfirmAction(null);

    if (action.type === 'delete') {
      setBusyFileId(action.file.id);
      setDriveError(null);
      setDriveStatus(null);
      try {
        await deleteDriveFile(token, action.file.id);
        setDriveStatus(`Deleted "${action.file.name}" from Google Drive.`);
        setFiles((prev) => prev.filter((f) => f.id !== action.file.id));
      } catch (err) {
        if (err instanceof DriveUnauthorizedError) {
          clearAccessToken();
          setToken(null);
          setNeedsAuth(true);
          setAuthNotice('Session expired. Please sign in again.');
        } else {
          setDriveError(err instanceof Error ? err.message : 'Failed to delete file.');
        }
      } finally {
        setBusyFileId(null);
      }
    } else if (action.type === 'overwrite') {
      setIsUploading(true);
      setDriveError(null);
      setDriveStatus(null);
      try {
        await updateDriveFileContent(
          token,
          action.existingFile.id,
          action.mimeType,
          action.newContent
        );
        setDriveStatus(`Updated "${action.existingFile.name}" in Google Drive.`);
        await fetchFiles(token, filterMode, searchTerm);
      } catch (err) {
        if (err instanceof DriveUnauthorizedError) {
          clearAccessToken();
          setToken(null);
          setNeedsAuth(true);
          setAuthNotice('Session expired. Please sign in again.');
        } else {
          setDriveError(err instanceof Error ? err.message : 'Failed to update file.');
        }
      } finally {
        setIsUploading(false);
      }
    }
  };

  return (
    <section id="drive" className="border-b border-[#1F2937]">
      <div className="max-w-[1280px] mx-auto px-6 py-16 space-y-8">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <div className="text-xs font-medium text-amber-400 mb-1">05. Cloud Dataset Sync</div>
            <h2 className="text-2xl lg:text-3xl font-display font-bold tracking-tight text-slate-50">
              Google Drive Workspace
            </h2>
            <p className="mt-2 text-sm text-slate-400 max-w-2xl">
              Connect Google Drive to browse your CSV film datasets or Google Sheets, load them
              directly into MovieIQ&apos;s Random Forest pipeline, and save prediction reports back to Drive.
            </p>
          </div>

          {!isCheckingAuth && !needsAuth && user && (
            <div className="flex items-center gap-3 text-xs">
              <span className="text-slate-300">{user.email ?? user.displayName ?? 'Connected'}</span>
              <button
                type="button"
                onClick={handleSignOut}
                className="inline-flex items-center gap-1.5 px-3 py-2 bg-[#111827] hover:bg-[#1E293B] border border-[#1F2937] rounded-lg text-slate-200 transition-colors cursor-pointer"
              >
                <LogOut className="w-3.5 h-3.5" />
                <span>Sign out</span>
              </button>
            </div>
          )}
        </div>

        {/* Checking Auth Spinner */}
        {isCheckingAuth && (
          <div className="bg-[#111827] border border-[#1F2937] rounded-xl p-10 flex items-center justify-center gap-3 text-sm text-slate-300">
            <RefreshCw className="w-4 h-4 animate-spin text-amber-400" />
            <span>Checking Google Drive session...</span>
          </div>
        )}

        {/* Signed-Out Connect Screen (No Fake/Seeded Drive Data) */}
        {!isCheckingAuth && needsAuth && (
          <div className="bg-[#111827] border border-[#1F2937] rounded-xl p-8 lg:p-10 grid grid-cols-1 lg:grid-cols-12 gap-8 items-center">
            <div className="lg:col-span-7 space-y-4">
              <div className="inline-flex items-center gap-2 text-xs font-medium text-amber-400">
                <HardDrive className="w-4 h-4" />
                <span>Google Drive Connection Required</span>
              </div>
              <h3 className="text-xl font-display font-bold text-slate-50">
                Connect Your Google Drive Account
              </h3>
              <p className="text-sm text-slate-300 leading-relaxed max-w-xl">
                With your permission, MovieIQ accesses Google Drive so you can browse CSV datasets
                and Google Sheets, import custom movie tables directly into the machine learning
                model, and save prediction reports or filtered exports back to your Drive.
              </p>
              {authNotice && (
                <div className="bg-red-500/10 border border-red-500/30 rounded-lg px-4 py-3 text-xs text-red-300">
                  {authNotice}
                </div>
              )}
            </div>

            <div className="lg:col-span-5 flex flex-col items-start lg:items-end justify-center gap-3">
              <GoogleSignInButton
                onClick={handleLogin}
                disabled={isLoggingIn}
                label={isLoggingIn ? 'Signing in...' : 'Sign in with Google'}
              />
              <span className="text-xs text-slate-400">
                Uses your Google account permissions in-session only.
              </span>
            </div>
          </div>
        )}

        {/* Authenticated Live Drive Workspace */}
        {!isCheckingAuth && !needsAuth && token && (
          <div className="space-y-5">
            {/* Action & Search Toolbar */}
            <div className="bg-[#111827] border border-[#1F2937] rounded-xl p-4 flex flex-wrap items-center justify-between gap-4">
              <div className="flex flex-wrap items-center gap-3 flex-1 min-w-[260px]">
                <form
                  onSubmit={(e) => {
                    e.preventDefault();
                    fetchFiles(token, filterMode, searchTerm);
                  }}
                  className="relative flex-1 min-w-[200px] max-w-xs"
                >
                  <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
                  <input
                    type="text"
                    value={searchTerm}
                    onChange={(e) => setSearchTerm(e.target.value)}
                    placeholder="Search Google Drive..."
                    className="w-full bg-[#0B0F19] border border-[#1F2937] rounded-lg pl-9 pr-3 py-2 text-xs text-slate-100 placeholder:text-slate-500 focus:outline-none focus:border-amber-500"
                  />
                </form>

                <div className="flex items-center gap-1 p-1 bg-[#0B0F19] border border-[#1F2937] rounded-lg">
                  {(
                    [
                      ['datasets', 'CSV & Sheets'],
                      ['all', 'All Files'],
                      ['folders', 'Folders'],
                    ] as const
                  ).map(([key, label]) => (
                    <button
                      key={key}
                      type="button"
                      onClick={() => setFilterMode(key)}
                      className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors cursor-pointer whitespace-nowrap shrink-0 ${
                        filterMode === key
                          ? 'bg-amber-500 text-slate-950'
                          : 'text-slate-300 hover:text-white'
                      }`}
                    >
                      {label}
                    </button>
                  ))}
                </div>

                <button
                  type="button"
                  onClick={() => fetchFiles(token, filterMode, searchTerm)}
                  disabled={isLoadingFiles}
                  className="inline-flex items-center gap-1.5 px-3 py-2 text-xs font-medium bg-[#0B0F19] hover:bg-[#1E293B] border border-[#1F2937] rounded-lg text-slate-200 transition-colors cursor-pointer whitespace-nowrap shrink-0"
                >
                  <RefreshCw className={`w-3.5 h-3.5 ${isLoadingFiles ? 'animate-spin' : ''}`} />
                  <span>Refresh</span>
                </button>
              </div>

              <div className="flex flex-wrap items-center gap-2 shrink-0">
                <button
                  type="button"
                  onClick={handleSaveFilteredDataset}
                  disabled={isUploading}
                  className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium bg-[#0B0F19] hover:bg-[#1E293B] border border-[#1F2937] rounded-lg text-slate-200 transition-colors cursor-pointer whitespace-nowrap shrink-0"
                >
                  <UploadCloud className="w-3.5 h-3.5 text-amber-400" />
                  <span>Save Dataset CSV</span>
                </button>
                <button
                  type="button"
                  onClick={handleSavePredictionReport}
                  disabled={isUploading}
                  className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-semibold bg-amber-500 hover:bg-amber-400 text-slate-950 rounded-lg transition-colors cursor-pointer whitespace-nowrap shrink-0"
                >
                  <UploadCloud className="w-3.5 h-3.5" />
                  <span>{isUploading ? 'Saving...' : 'Save Prediction Report'}</span>
                </button>
              </div>
            </div>

            {driveStatus && (
              <div className="bg-emerald-500/10 border border-emerald-500/35 rounded-lg px-4 py-3 flex items-center gap-2 text-xs text-emerald-300">
                <CheckCircle2 className="w-4 h-4 shrink-0" />
                <span>{driveStatus}</span>
              </div>
            )}

            {driveError && (
              <div className="bg-red-500/10 border border-red-500/35 rounded-lg px-4 py-3 flex flex-wrap items-center justify-between gap-3 text-xs text-red-300">
                <span>{driveError}</span>
                <button
                  type="button"
                  onClick={() => fetchFiles(token, filterMode, searchTerm)}
                  className="px-3 py-1 bg-red-500/20 hover:bg-red-500/30 rounded-md font-medium text-red-200 cursor-pointer"
                >
                  Retry
                </button>
              </div>
            )}

            {/* File List Table */}
            <div className="bg-[#111827] border border-[#1F2937] rounded-xl overflow-hidden">
              {isLoadingFiles ? (
                <div className="p-5 space-y-3">
                  {[1, 2, 3, 4].map((row) => (
                    <div
                      key={row}
                      className="h-10 bg-[#0B0F19] border border-[#1F2937] rounded-lg animate-pulse"
                    />
                  ))}
                </div>
              ) : files.length === 0 ? (
                <div className="p-10 text-center space-y-2">
                  <p className="text-sm text-slate-300 font-medium">
                    No matching files found in your Google Drive.
                  </p>
                  <p className="text-xs text-slate-400">
                    Try switching to &quot;All Files&quot; or save a MovieIQ prediction report or CSV above.
                  </p>
                </div>
              ) : (
                <div className="overflow-x-auto">
                  <table className="w-full text-xs min-w-[680px]">
                    <thead>
                      <tr className="border-b border-[#1F2937] text-slate-400 bg-[#0F1624]">
                        <th className="py-3 px-4 text-left font-medium">Name</th>
                        <th className="py-3 px-4 text-left font-medium">Type</th>
                        <th className="py-3 px-4 text-right font-medium">Size</th>
                        <th className="py-3 px-4 text-right font-medium">Modified</th>
                        <th className="py-3 px-4 text-right font-medium">Actions</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#1F2937]">
                      {files.map((file) => {
                        const isFolder = file.mimeType === 'application/vnd.google-apps.folder';
                        const canLoad = isDatasetFile(file);
                        const isBusy = busyFileId === file.id;

                        return (
                          <tr key={file.id} className="h-12 hover:bg-[#1E293B]/40">
                            <td className="px-4 font-medium text-slate-100">
                              <div className="flex items-center gap-2.5">
                                {isFolder ? (
                                  <Folder className="w-4 h-4 text-amber-400 shrink-0" />
                                ) : canLoad ? (
                                  <FileSpreadsheet className="w-4 h-4 text-emerald-400 shrink-0" />
                                ) : (
                                  <FileText className="w-4 h-4 text-slate-400 shrink-0" />
                                )}
                                <span className="truncate max-w-[260px]">{file.name}</span>
                              </div>
                            </td>
                            <td className="px-4 text-slate-400">
                              {isFolder
                                ? 'Folder'
                                : file.mimeType === 'application/vnd.google-apps.spreadsheet'
                                  ? 'Google Sheet'
                                  : file.name.toLowerCase().endsWith('.csv')
                                    ? 'CSV Dataset'
                                    : 'File'}
                            </td>
                            <td className="px-4 text-right font-mono tabular-nums text-slate-300">
                              {formatBytes(file.size)}
                            </td>
                            <td className="px-4 text-right font-mono tabular-nums text-slate-400">
                              {formatModifiedDate(file.modifiedTime)}
                            </td>
                            <td className="px-4 text-right">
                              <div className="inline-flex items-center justify-end gap-2">
                                {canLoad && (
                                  <button
                                    type="button"
                                    disabled={isBusy}
                                    onClick={() => handleLoadDataset(file)}
                                    className="px-2.5 py-1.5 text-xs font-medium bg-amber-500/15 hover:bg-amber-500/25 border border-amber-500/35 text-amber-300 rounded-md transition-colors cursor-pointer whitespace-nowrap"
                                  >
                                    {isBusy ? 'Loading...' : 'Load into MovieIQ'}
                                  </button>
                                )}
                                {file.webViewLink && (
                                  <a
                                    href={file.webViewLink}
                                    target="_blank"
                                    rel="noopener noreferrer"
                                    className="p-1.5 text-slate-400 hover:text-slate-100 transition-colors"
                                    title="Open in Google Drive"
                                  >
                                    <ExternalLink className="w-3.5 h-3.5" />
                                  </a>
                                )}
                                <button
                                  type="button"
                                  disabled={isBusy}
                                  onClick={() => setConfirmAction({ type: 'delete', file })}
                                  className="p-1.5 text-slate-400 hover:text-red-400 transition-colors cursor-pointer"
                                  title="Delete from Google Drive"
                                >
                                  <Trash2 className="w-3.5 h-3.5" />
                                </button>
                              </div>
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          </div>
        )}
      </div>

      {/* Explicit User Confirmation Modal for Mutating / Destructive Drive Actions */}
      {confirmAction && (
        <div className="fixed inset-0 z-50 bg-black/75 backdrop-blur-sm flex items-center justify-center p-4">
          <div className="bg-[#111827] border border-[#1F2937] rounded-xl max-w-md w-full p-6 space-y-4">
            <div className="flex items-start gap-3">
              <AlertTriangle className="w-5 h-5 text-amber-400 shrink-0 mt-0.5" />
              <div className="space-y-1.5">
                <h3 className="text-base font-display font-semibold text-slate-100">
                  {confirmAction.type === 'delete'
                    ? 'Delete file from Google Drive?'
                    : 'Overwrite existing Drive file?'}
                </h3>
                <p className="text-xs text-slate-300 leading-relaxed">
                  {confirmAction.type === 'delete'
                    ? `Are you sure you want to permanently delete "${confirmAction.file.name}" from your Google Drive? This action cannot be undone.`
                    : `A file named "${confirmAction.existingFile.name}" already exists in your Google Drive. Confirm to replace its contents with the latest MovieIQ export.`}
                </p>
              </div>
            </div>

            <div className="flex items-center justify-end gap-3 pt-2">
              <button
                type="button"
                onClick={() => setConfirmAction(null)}
                className="px-4 py-2 text-xs font-medium bg-[#0B0F19] hover:bg-[#1E293B] border border-[#1F2937] text-slate-200 rounded-lg cursor-pointer"
              >
                Cancel
              </button>
              <button
                type="button"
                onClick={executeConfirmedAction}
                className={`px-4 py-2 text-xs font-semibold rounded-lg cursor-pointer ${
                  confirmAction.type === 'delete'
                    ? 'bg-red-500 hover:bg-red-400 text-white'
                    : 'bg-amber-500 hover:bg-amber-400 text-slate-950'
                }`}
              >
                {confirmAction.type === 'delete' ? 'Confirm Delete' : 'Confirm Overwrite'}
              </button>
            </div>
          </div>
        </div>
      )}
    </section>
  );
};
