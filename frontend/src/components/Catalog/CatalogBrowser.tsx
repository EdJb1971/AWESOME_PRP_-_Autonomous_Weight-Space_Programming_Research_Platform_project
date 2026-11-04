import React, { useEffect, useState } from "react";
import { apiClient, CatalogEntriesResponse, CatalogRecord } from "../../api/client";
import { Database, Search, ShieldCheck, ChevronRight, X, ExternalLink } from "lucide-react";

interface CatalogBrowserProps {
  onSelectPatch?: (patchId: string) => void;
}

export const CatalogBrowser: React.FC<CatalogBrowserProps> = ({ onSelectPatch }) => {
  const [query, setQuery] = useState("");
  const [targetLayer, setTargetLayer] = useState("");
  const [catalogData, setCatalogData] = useState<CatalogEntriesResponse | null>(null);
  const [selectedEntry, setSelectedEntry] = useState<CatalogRecord | null>(null);
  const [loading, setLoading] = useState(false);

  const fetchEntries = async () => {
    setLoading(true);
    try {
      const res = await apiClient.getCatalogEntries(query, targetLayer, 30);
      setCatalogData(res);
    } catch (_) {
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchEntries();
  }, [query, targetLayer]);

  const handleInspectDetail = async (catalogId: string) => {
    try {
      const rec = await apiClient.getCatalogEntryDetail(catalogId);
      setSelectedEntry(rec);
    } catch (_) {}
  };

  return (
    <div className="bg-slate-900 border border-slate-800 rounded-xl p-4 flex flex-col h-full overflow-hidden">
      <div className="flex items-center justify-between pb-3 border-b border-slate-800 mb-3">
        <div className="flex items-center gap-2">
          <Database className="w-5 h-5 text-indigo-400" />
          <h3 className="font-semibold text-slate-100 text-sm tracking-wide">
            Transformation Catalog & Lineage Registry
          </h3>
        </div>
        <span className="text-xs font-mono text-indigo-300 bg-indigo-950 px-2 py-0.5 rounded border border-indigo-800">
          {catalogData ? catalogData.total : 0} Verified Transformations
        </span>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5 mb-3">
        <div className="relative">
          <Search className="w-4 h-4 text-slate-400 absolute left-2.5 top-2.5" />
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search by hypothesis or category..."
            className="w-full bg-slate-950 border border-slate-800 rounded-lg pl-8 pr-3 py-1.5 text-xs text-slate-200 focus:outline-none focus:border-indigo-500"
          />
        </div>
        <input
          type="text"
          value={targetLayer}
          onChange={(e) => setTargetLayer(e.target.value)}
          placeholder="Filter by target layer (e.g., layers.0)..."
          className="w-full bg-slate-950 border border-slate-800 rounded-lg px-3 py-1.5 text-xs text-slate-200 font-mono focus:outline-none focus:border-indigo-500"
        />
      </div>

      <div className="flex-1 overflow-y-auto space-y-2 pr-1 custom-scrollbar">
        {!catalogData || catalogData.entries.length === 0 ? (
          <div className="p-12 text-center text-xs text-slate-500">
            No verified transformations match the filter criteria.
          </div>
        ) : (
          catalogData.entries.map((entry) => (
            <div
              key={entry.catalog_id}
              onClick={() => handleInspectDetail(entry.catalog_id)}
              className="p-3 bg-slate-950 hover:bg-slate-800/50 border border-slate-800 rounded-lg transition-all cursor-pointer flex items-center justify-between group"
            >
              <div className="min-w-0 pr-3">
                <div className="flex items-center gap-2 mb-1">
                  <span className="font-mono font-bold text-xs text-indigo-300">
                    {entry.patch_name}
                  </span>
                  <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-slate-900 border border-slate-800 text-slate-400">
                    {entry.transform_category}
                  </span>
                  <span className="text-[10px] font-mono text-slate-500">
                    {entry.target_layer}
                  </span>
                </div>
                <p className="text-xs text-slate-300 truncate max-w-xl">
                  {entry.hypothesis}
                </p>
              </div>
              <div className="flex items-center gap-3 shrink-0">
                <div className="text-right text-xs font-mono">
                  <span className="text-slate-500 block text-[10px]">Gain</span>
                  <span className="text-emerald-400 font-semibold">
                    +{(entry.candidate_score - entry.baseline_score).toFixed(3)}
                  </span>
                </div>
                <ChevronRight className="w-4 h-4 text-slate-600 group-hover:text-indigo-400 transition-colors" />
              </div>
            </div>
          ))
        )}
      </div>

      {selectedEntry && (
        <div className="fixed inset-0 bg-slate-950/80 backdrop-blur-sm z-50 flex items-center justify-center p-4">
          <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 max-w-2xl w-full max-h-[85vh] overflow-y-auto custom-scrollbar shadow-2xl">
            <div className="flex items-center justify-between pb-3 border-b border-slate-800 mb-4">
              <div className="flex items-center gap-2">
                <ShieldCheck className="w-5 h-5 text-emerald-400" />
                <h4 className="font-semibold text-slate-100 text-sm">
                  Catalog Artifact: {selectedEntry.patch_name}
                </h4>
              </div>
              <button
                onClick={() => setSelectedEntry(null)}
                className="p-1 text-slate-400 hover:text-slate-200"
              >
                <X className="w-4 h-4" />
              </button>
            </div>

            <div className="space-y-3 text-xs">
              <div>
                <span className="text-slate-500 uppercase font-mono text-[10px] block">Hypothesis</span>
                <p className="text-slate-200 mt-0.5">{selectedEntry.hypothesis}</p>
              </div>
              <div className="grid grid-cols-2 gap-3">
                <div className="p-2.5 bg-slate-950 rounded border border-slate-800 font-mono">
                  <span className="text-slate-500 text-[10px] block">Target Tensor</span>
                  <span className="text-indigo-300 font-semibold">{selectedEntry.target_layer}</span>
                </div>
                <div className="p-2.5 bg-slate-950 rounded border border-slate-800 font-mono">
                  <span className="text-slate-500 text-[10px] block">Category</span>
                  <span className="text-emerald-400 font-semibold">{selectedEntry.transform_category}</span>
                </div>
              </div>
              <div>
                <span className="text-slate-500 uppercase font-mono text-[10px] block mb-1">Mathematical Definition</span>
                <pre className="bg-slate-950 p-2 rounded border border-slate-800 font-mono text-[11px] text-slate-300 overflow-x-auto">
                  {JSON.stringify(selectedEntry.mathematical_definition, null, 2)}
                </pre>
              </div>
              <div>
                <span className="text-slate-500 uppercase font-mono text-[10px] block mb-1">Regression Matrix Controls</span>
                <pre className="bg-slate-950 p-2 rounded border border-slate-800 font-mono text-[11px] text-emerald-300 overflow-x-auto">
                  {JSON.stringify(selectedEntry.regression_matrix, null, 2)}
                </pre>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
