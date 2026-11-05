import React, { createContext, useCallback, useContext, useState } from "react";
import { CheckCircle2, AlertCircle, Info, X, ExternalLink } from "lucide-react";

export interface ProvenanceToast {
  id: string;
  title: string;
  detail?: string;
  kind?: "success" | "error" | "info";
  stateId?: string | null;
  contentDigest?: string | null;
  href?: string;
}

interface ToastContextValue {
  pushToast: (toast: Omit<ProvenanceToast, "id">) => void;
  dismissToast: (id: string) => void;
}

const ToastContext = createContext<ToastContextValue>({
  pushToast: () => {},
  dismissToast: () => {},
});

export function useToasts(): ToastContextValue {
  return useContext(ToastContext);
}

export const ToastProvider: React.FC<{ children: React.ReactNode; onNavigate?: (path: string) => void }> = ({
  children,
  onNavigate,
}) => {
  const [toasts, setToasts] = useState<ProvenanceToast[]>([]);

  const dismissToast = useCallback((id: string) => {
    setToasts((prev) => prev.filter((t) => t.id !== id));
  }, []);

  const pushToast = useCallback((toast: Omit<ProvenanceToast, "id">) => {
    const id = `toast-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
    setToasts((prev) => [...prev.slice(-4), { ...toast, id }]);
  }, []);

  return (
    <ToastContext.Provider value={{ pushToast, dismissToast }}>
      {children}
      {toasts.length > 0 && (
        <div
          role="region"
          aria-label="Provenance notifications"
          className="fixed bottom-4 right-4 z-50 flex flex-col gap-2 max-w-sm w-full pointer-events-none"
        >
          {toasts.map((toast) => (
            <div
              key={toast.id}
              role="status"
              className={`pointer-events-auto rounded-xl border p-3 shadow-xl backdrop-blur text-xs space-y-1.5 transition-all ${
                toast.kind === "error"
                  ? "bg-rose-950/95 border-rose-800 text-rose-100"
                  : toast.kind === "info"
                  ? "bg-slate-900/95 border-slate-700 text-slate-100"
                  : "bg-slate-900/95 border-emerald-800/80 text-slate-100"
              }`}
            >
              <div className="flex items-start justify-between gap-2">
                <div className="flex items-center gap-1.5 font-semibold">
                  {toast.kind === "error" ? (
                    <AlertCircle className="w-4 h-4 text-rose-400 shrink-0" />
                  ) : toast.kind === "info" ? (
                    <Info className="w-4 h-4 text-indigo-400 shrink-0" />
                  ) : (
                    <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />
                  )}
                  <span>{toast.title}</span>
                </div>
                <button
                  aria-label="Dismiss notification"
                  onClick={() => dismissToast(toast.id)}
                  className="text-slate-400 hover:text-white"
                >
                  <X className="w-3.5 h-3.5" />
                </button>
              </div>
              {toast.detail && <p className="text-slate-300">{toast.detail}</p>}
              {(toast.stateId || toast.contentDigest) && (
                <div className="font-mono text-[10px] text-emerald-300 bg-slate-950/80 rounded px-2 py-1 border border-slate-800 break-all">
                  {toast.stateId && <div>State: {toast.stateId.slice(0, 16)}…</div>}
                  {toast.contentDigest && <div>Digest: {toast.contentDigest.slice(0, 16)}…</div>}
                </div>
              )}
              {toast.href && onNavigate && (
                <button
                  onClick={() => {
                    onNavigate(toast.href!);
                    dismissToast(toast.id);
                  }}
                  className="inline-flex items-center gap-1 text-[11px] font-medium text-indigo-300 hover:text-indigo-200 underline"
                >
                  <span>Inspect provenance</span>
                  <ExternalLink className="w-3 h-3" />
                </button>
              )}
            </div>
          ))}
        </div>
      )}
    </ToastContext.Provider>
  );
};
