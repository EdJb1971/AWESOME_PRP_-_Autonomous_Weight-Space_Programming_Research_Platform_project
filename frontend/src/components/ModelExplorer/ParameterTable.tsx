import React, { useState } from "react";
import type { ModelStructure } from "../../api/client";
import { Layers, Search, ChevronRight, Box } from "lucide-react";

interface ParameterTableProps {
  layers: ModelStructure["parameters"];
  totalParameters: number;
  modelId: string;
  selectedTensor: string | null;
  onSelectTensor: (layerName: string) => void;
}

export const ParameterTable: React.FC<ParameterTableProps> = ({
  layers,
  totalParameters,
  modelId,
  selectedTensor,
  onSelectTensor,
}) => {
  const [search, setSearch] = useState("");

  const filtered = layers.filter((l) =>
    l.name.toLowerCase().includes(search.toLowerCase())
  );

  return (
    <div className="bg-slate-900 border border-slate-800 rounded-xl p-4 flex flex-col h-full">
      <div className="flex items-center justify-between pb-3 border-b border-slate-800 mb-3">
        <div className="flex items-center gap-2">
          <Layers className="w-5 h-5 text-indigo-400" />
          <h3 className="font-semibold text-slate-100 text-sm tracking-wide">
            Parameter Table
          </h3>
        </div>
        <span className="px-2 py-0.5 text-xs font-mono bg-indigo-950 text-indigo-300 rounded border border-indigo-800">
          {totalParameters.toLocaleString()} params
        </span>
      </div>

      <div className="relative mb-3">
        <Search className="w-4 h-4 text-slate-400 absolute left-2.5 top-2.5" />
        <input
          type="text"
          value={search}
          onChange={(e) => setSearch(e.target.value)}
          placeholder="Search parameter tensor..."
          className="w-full bg-slate-950 border border-slate-800 rounded-lg pl-8 pr-3 py-1.5 text-xs text-slate-200 placeholder-slate-500 focus:outline-none focus:border-indigo-500 transition-colors"
        />
      </div>

      <div className="text-xs text-slate-400 mb-2 font-mono flex justify-between">
        <span>Model: {modelId || "None Loaded"}</span>
        <span>{filtered.length} tensors</span>
      </div>

      <div className="overflow-y-auto flex-1 pr-1 space-y-1.5 custom-scrollbar">
        {filtered.length === 0 ? (
          <div className="p-8 text-center text-xs text-slate-500">
            No matching layers discovered.
          </div>
        ) : (
          filtered.map((layer) => {
            const isSelected = selectedTensor === layer.name;
            return (
              <button
                key={layer.name}
                onClick={() => onSelectTensor(layer.name)}
                className={`w-full text-left p-2.5 rounded-lg border transition-all flex items-center justify-between group ${
                  isSelected
                    ? "bg-indigo-950/60 border-indigo-500/80 text-indigo-100 shadow-sm shadow-indigo-900/50"
                    : "bg-slate-950/40 border-slate-800/80 hover:bg-slate-800/60 hover:border-slate-700 text-slate-300"
                }`}
              >
                <div className="flex items-center gap-2 min-w-0 pr-2">
                  <Box
                    className={`w-4 h-4 shrink-0 ${
                      isSelected ? "text-indigo-400" : "text-slate-500 group-hover:text-slate-400"
                    }`}
                  />
                  <span className="font-mono text-xs truncate font-medium">
                    {layer.name}
                    <span className="block text-[10px] text-slate-400">Owner: {layer.owner_module || "(root)"}{layer.tied_to ? ` · tied to ${layer.tied_to}` : ""}</span>
                  </span>
                </div>
                <div className="flex items-center gap-2 shrink-0">
                  <span className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-slate-900 border border-slate-800 text-slate-400">
                    [{layer.shape.join(", ")}]
                  </span>
                  <span className="text-[10px] font-mono text-slate-500">
                    {layer.numel.toLocaleString()}
                  </span>
                  <ChevronRight
                    className={`w-3.5 h-3.5 transition-transform ${
                      isSelected
                        ? "translate-x-0.5 text-indigo-400"
                        : "text-slate-600 group-hover:translate-x-0.5 group-hover:text-slate-400"
                    }`}
                  />
                </div>
              </button>
            );
          })
        )}
      </div>
    </div>
  );
};
