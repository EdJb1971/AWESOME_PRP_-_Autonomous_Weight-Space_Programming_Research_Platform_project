import React, { useEffect, useState } from "react";
import { Command, Search, X, ArrowRight } from "lucide-react";

export interface PaletteAction {
  id: string;
  label: string;
  category: string;
  shortcut?: string;
  onSelect: () => void;
}

export const CommandPalette: React.FC<{
  open: boolean;
  onClose: () => void;
  actions: PaletteAction[];
}> = ({ open, onClose, actions }) => {
  const [filter, setFilter] = useState("");
  const [selectedIndex, setSelectedIndex] = useState(0);

  const filtered = actions.filter(
    (action) =>
      action.label.toLowerCase().includes(filter.toLowerCase()) ||
      action.category.toLowerCase().includes(filter.toLowerCase()),
  );

  useEffect(() => {
    setSelectedIndex(0);
  }, [filter, open]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        onClose();
      } else if (e.key === "ArrowDown") {
        e.preventDefault();
        setSelectedIndex((idx) => (filtered.length ? (idx + 1) % filtered.length : 0));
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        setSelectedIndex((idx) => (filtered.length ? (idx - 1 + filtered.length) % filtered.length : 0));
      } else if (e.key === "Enter" && filtered[selectedIndex]) {
        e.preventDefault();
        filtered[selectedIndex].onSelect();
        onClose();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, filtered, selectedIndex, onClose]);

  if (!open) return null;

  return (
    <div
      role="dialog"
      aria-label="Command palette"
      className="fixed inset-0 z-50 bg-slate-950/75 backdrop-blur-sm flex items-start justify-center pt-20 p-4"
      onClick={onClose}
    >
      <div
        className="bg-slate-900 border border-slate-700 rounded-xl shadow-2xl max-w-lg w-full overflow-hidden"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center gap-2 px-3.5 py-2.5 border-b border-slate-800">
          <Search className="w-4 h-4 text-indigo-400 shrink-0" />
          <input
            aria-label="Filter commands"
            autoFocus
            value={filter}
            onChange={(e) => setFilter(e.target.value)}
            placeholder="Type a command or jump to a view (Esc to close)..."
            className="w-full bg-transparent text-xs text-slate-100 focus:outline-none"
          />
          <button aria-label="Close command palette" onClick={onClose} className="text-slate-400 hover:text-white">
            <X className="w-4 h-4" />
          </button>
        </div>
        <ul role="listbox" aria-label="Available commands" className="max-h-72 overflow-y-auto p-1.5 space-y-1 custom-scrollbar">
          {filtered.length === 0 ? (
            <li className="p-4 text-center text-xs text-slate-500">No matching commands.</li>
          ) : (
            filtered.map((action, index) => (
              <li key={action.id}>
                <button
                  role="option"
                  aria-selected={index === selectedIndex}
                  onClick={() => {
                    action.onSelect();
                    onClose();
                  }}
                  className={`w-full flex items-center justify-between px-3 py-2 rounded-lg text-xs text-left transition-colors ${
                    index === selectedIndex
                      ? "bg-indigo-600 text-white"
                      : "text-slate-200 hover:bg-slate-800"
                  }`}
                >
                  <div className="flex items-center gap-2">
                    <Command className="w-3.5 h-3.5 opacity-75" />
                    <span className="font-medium">{action.label}</span>
                    <span className="text-[10px] opacity-75 font-mono">({action.category})</span>
                  </div>
                  <div className="flex items-center gap-2">
                    {action.shortcut && (
                      <kbd className="px-1.5 py-0.5 text-[10px] font-mono rounded bg-slate-950/60 border border-slate-700">
                        {action.shortcut}
                      </kbd>
                    )}
                    <ArrowRight className="w-3.5 h-3.5 opacity-75" />
                  </div>
                </button>
              </li>
            ))
          )}
        </ul>
      </div>
    </div>
  );
};
