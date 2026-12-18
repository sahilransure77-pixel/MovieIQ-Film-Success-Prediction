import React, { useState } from 'react';
import { Check, Copy, Download, Terminal } from 'lucide-react';
import movieIqPyRaw from '../../MovieIQ/MovieIQ.py?raw';
import requirementsTxtRaw from '../../MovieIQ/requirements.txt?raw';
import readmeMdRaw from '../../MovieIQ/README.md?raw';
import streamlitConfigRaw from '../../MovieIQ/.streamlit/config.toml?raw';
import moviesCsvRaw from '../../MovieIQ/data/movies.csv?raw';

interface FileEntry {
  path: string;
  filename: string;
  language: string;
  content: string;
}

const PROJECT_FILES: FileEntry[] = [
  {
    path: 'MovieIQ/MovieIQ.py',
    filename: 'MovieIQ.py',
    language: 'python',
    content: movieIqPyRaw,
  },
  {
    path: 'MovieIQ/requirements.txt',
    filename: 'requirements.txt',
    language: 'text',
    content: requirementsTxtRaw,
  },
  {
    path: 'MovieIQ/README.md',
    filename: 'README.md',
    language: 'markdown',
    content: readmeMdRaw,
  },
  {
    path: 'MovieIQ/.streamlit/config.toml',
    filename: 'config.toml',
    language: 'toml',
    content: streamlitConfigRaw,
  },
  {
    path: 'MovieIQ/data/movies.csv',
    filename: 'movies.csv',
    language: 'csv',
    content: moviesCsvRaw.split('\n').slice(0, 60).join('\n') + '\n... (full 525-row dataset available via Download)',
  },
];

function triggerDownload(filename: string, content: string) {
  const blob = new Blob([content], { type: 'text/plain;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

export const CodeExportView: React.FC = () => {
  const [selectedPath, setSelectedPath] = useState<string>(PROJECT_FILES[0].path);
  const [copiedPath, setCopiedPath] = useState<string | null>(null);

  const activeFile = PROJECT_FILES.find((f) => f.path === selectedPath) ?? PROJECT_FILES[0];
  const fullDownloadContent =
    activeFile.path === 'MovieIQ/data/movies.csv' ? moviesCsvRaw : activeFile.content;

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(fullDownloadContent);
      setCopiedPath(activeFile.path);
      setTimeout(() => setCopiedPath(null), 1800);
    } catch {
      // Clipboard blocked in sandboxed frames
    }
  };

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-[#111827] border border-[#1F2937] rounded-xl p-5">
          <div className="flex items-center gap-2 text-amber-400 text-sm font-semibold mb-3">
            <Terminal className="w-4 h-4" />
            <span>VS Code Local Execution</span>
          </div>
          <ol className="text-sm text-slate-300 space-y-2 list-decimal list-inside">
            <li>Open the <code className="text-amber-300">MovieIQ/</code> folder in VS Code.</li>
            <li>Create and activate a Python virtual environment.</li>
            <li>Install dependencies and launch Streamlit:</li>
          </ol>
          <pre className="mt-3 bg-[#0B0F19] border border-[#1F2937] rounded-lg p-3.5 text-xs text-slate-200 overflow-x-auto">
{`pip install -r requirements.txt
streamlit run MovieIQ.py`}
          </pre>
        </div>

        <div className="bg-[#111827] border border-[#1F2937] rounded-xl p-5">
          <h3 className="text-sm font-semibold text-slate-100 mb-3">Streamlit Community Cloud Deployment</h3>
          <ol className="text-sm text-slate-300 space-y-2 list-decimal list-inside">
            <li>Push <code className="text-amber-300">MovieIQ/</code> (including <code className="text-amber-300">data/movies.csv</code> and <code className="text-amber-300">requirements.txt</code>) to GitHub.</li>
            <li>Log in at <span className="text-slate-100 font-medium">share.streamlit.io</span> and select <span className="text-slate-100 font-medium">New app</span>.</li>
            <li>Point <span className="text-slate-100 font-medium">Main file path</span> to <code className="text-amber-300">MovieIQ.py</code> and click Deploy.</li>
          </ol>
        </div>
      </div>

      <div className="bg-[#111827] border border-[#1F2937] rounded-xl overflow-hidden">
        <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-3 border-b border-[#1F2937] bg-[#0F1624]">
          <div className="flex flex-wrap items-center gap-1.5">
            {PROJECT_FILES.map((file) => (
              <button
                key={file.path}
                onClick={() => setSelectedPath(file.path)}
                className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  selectedPath === file.path
                    ? 'bg-amber-500 text-slate-950'
                    : 'text-slate-300 hover:bg-[#1E293B]'
                }`}
              >
                {file.path}
              </button>
            ))}
          </div>

          <div className="flex items-center gap-2 shrink-0">
            <button
              onClick={handleCopy}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium bg-[#1E293B] hover:bg-slate-700 text-slate-200 rounded-md transition-colors cursor-pointer"
            >
              {copiedPath === activeFile.path ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5" />}
              <span>{copiedPath === activeFile.path ? 'Copied' : 'Copy'}</span>
            </button>
            <button
              onClick={() => triggerDownload(activeFile.filename, fullDownloadContent)}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium bg-amber-500 hover:bg-amber-400 text-slate-950 rounded-md transition-colors cursor-pointer"
            >
              <Download className="w-3.5 h-3.5" />
              <span>Download {activeFile.filename}</span>
            </button>
          </div>
        </div>

        <pre className="p-4 text-xs leading-relaxed text-slate-200 overflow-x-auto max-h-[540px] bg-[#0B0F19]">
          <code>{activeFile.content}</code>
        </pre>
      </div>
    </div>
  );
};
