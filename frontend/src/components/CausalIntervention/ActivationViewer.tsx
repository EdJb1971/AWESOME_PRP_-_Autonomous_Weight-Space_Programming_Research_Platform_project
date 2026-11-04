import React, { useState } from "react";
import { apiClient, CausalEffectReport, TraceResult } from "../../api/client";
import { Activity, Play, Zap, ArrowRight, ShieldCheck, AlertCircle } from "lucide-react";

interface ActivationViewerProps {
  modelId: string;
  selectedLayer: string | null;
}

export const ActivationViewer: React.FC<ActivationViewerProps> = ({
  modelId,
  selectedLayer,
}) => {
  const [basePrompt, setBasePrompt] = useState("The capital of France is Paris");
  const [sourcePrompt, setSourcePrompt] = useState("The capital of Germany is Berlin");
  const [interventionType, setInterventionType] = useState<"patch" | "ablate" | "steer">("patch");
  const [steeringScale, setSteeringScale] = useState<number>(1.5);

  const [report, setReport] = useState<CausalEffectReport | null>(null);
  const [traceResult, setTraceResult] = useState<TraceResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleRunIntervention = async () => {
    if (!selectedLayer) {
      setError("Please select a target layer from the architecture tree");
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const res = await apiClient.causalIntervene({
        model_id: modelId,
        base_prompt: basePrompt,
        source_prompt: interventionType === "patch" ? sourcePrompt : undefined,
        target_layer: selectedLayer,
        intervention_type: interventionType,
        steering_scale: steeringScale,
      });
      setReport(res);

      const trace = await apiClient.traceActivations(modelId, basePrompt, [selectedLayer]);
      setTraceResult(trace);
    } catch (err: any) {
      setError(err.message || "Intervention failed");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="bg-slate-900 border border-slate-800 rounded-xl p-4 flex flex-col h-full overflow-y-auto custom-scrollbar">
      <div className="flex items-center justify-between pb-3 border-b border-slate-800 mb-3">
        <div className="flex items-center gap-2">
          <Activity className="w-5 h-5 text-indigo-400" />
          <h3 className="font-semibold text-slate-100 text-sm tracking-wide">
            Causal Activation Intervention & Tracing
          </h3>
        </div>
        <span className="text-xs font-mono text-slate-400 bg-slate-950 px-2 py-0.5 rounded border border-slate-800">
          Layer: {selectedLayer || "None selected"}
        </span>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-3 mb-4">
        <div>
          <label className="text-[11px] font-medium text-slate-400 block mb-1">
            Base Prompt (Subject of Intervention)
          </label>
          <textarea
            value={basePrompt}
            onChange={(e) => setBasePrompt(e.target.value)}
            rows={2}
            className="w-full bg-slate-950 border border-slate-800 rounded-lg p-2 text-xs text-slate-200 focus:outline-none focus:border-indigo-500 font-mono"
          />
        </div>
        <div>
          <label className="text-[11px] font-medium text-slate-400 block mb-1">
            Donor Source Prompt (for Patch operations)
          </label>
          <textarea
            value={sourcePrompt}
            onChange={(e) => setSourcePrompt(e.target.value)}
            rows={2}
            disabled={interventionType !== "patch"}
            className="w-full bg-slate-950 border border-slate-800 rounded-lg p-2 text-xs text-slate-200 focus:outline-none focus:border-indigo-500 font-mono disabled:opacity-40"
          />
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-3 p-3 bg-slate-950 rounded-lg border border-slate-800 mb-4">
        <div className="flex items-center gap-2">
          <span className="text-xs text-slate-400">Type:</span>
          <div className="flex rounded bg-slate-900 p-0.5 border border-slate-800">
            {(<React.Fragment key="type-selector">
              {(Array.isArray(["patch", "ablate", "steer"]) ? (["patch", "ablate", "steer"] as const) : []).map((t) => (
                <button
                  key={t}
                  onClick={() => setInterventionType(t)}
                  className={`px-2.5 py-1 text-xs rounded uppercase font-mono font-medium transition-colors ${
                    interventionType === t
                      ? "bg-indigo-600 text-white"
                      : "text-slate-400 hover:text-slate-200"
                  }`}
                >
                  {t}
                </button>
              ))}
            </React.Fragment>)}
          </div>
        </div>

        {interventionType === "steer" && (
          <div className="flex items-center gap-2">
            <span className="text-xs text-slate-400">Scale ({steeringScale.toFixed(1)}x):</span>
            <input
              type="range"
              min={0.1}
              max={5.0}
              step={0.1}
              value={steeringScale}
              onChange={(e) => setSteeringScale(parseFloat(e.target.value))}
              className="accent-indigo-500 cursor-pointer w-24"
            />
          </div>
        )}

        <button
          onClick={handleRunIntervention}
          disabled={loading || !selectedLayer}
          className="ml-auto px-4 py-1.5 bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 text-white rounded-lg text-xs font-medium flex items-center gap-1.5 transition-colors shadow-sm shadow-indigo-900/50"
        >
          {loading ? <Zap className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
          Execute Causal Run
        </button>
      </div>

      {error && (
        <div className="p-3 bg-rose-950/40 border border-rose-800 rounded-lg text-rose-300 text-xs flex items-center gap-2 mb-4">
          <AlertCircle className="w-4 h-4 text-rose-400 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {report && (
        <div className="space-y-3">
          <div className="grid grid-cols-2 gap-3">
            <div className="bg-slate-950 p-3 rounded-lg border border-slate-800">
              <span className="text-[10px] text-slate-400 uppercase tracking-wider block mb-1">
                KL Divergence Metric
              </span>
              <span className="text-lg font-mono font-semibold text-indigo-300">
                {report.kl_divergence.toFixed(4)}
              </span>
            </div>
            <div className="bg-slate-950 p-3 rounded-lg border border-slate-800">
              <span className="text-[10px] text-slate-400 uppercase tracking-wider block mb-1">
                Causal Effect Magnitude
              </span>
              <span className="text-lg font-mono font-semibold text-emerald-400">
                {report.causal_effect_score.toFixed(4)}
              </span>
            </div>
          </div>

          <div className="bg-slate-950 p-3 rounded-lg border border-slate-800">
            <span className="text-xs font-medium text-slate-300 block mb-2">
              Logit Probability Shift (Baseline vs Intervened)
            </span>
            <div className="space-y-1.5">
              {report.baseline_logits.slice(0, 5).map((base, idx) => {
                const intv = report.intervened_logits[idx] ?? base;
                return (
                  <div key={idx} className="flex items-center gap-2 text-xs font-mono">
                    <span className="text-slate-500 w-12">Token #{idx}:</span>
                    <span className="text-slate-300 w-16">{base.toFixed(3)}</span>
                    <ArrowRight className="w-3 h-3 text-indigo-400" />
                    <span className="text-indigo-300 w-16">{intv.toFixed(3)}</span>
                    <span
                      className={`text-[10px] px-1 rounded ${
                        intv > base ? "text-emerald-400 bg-emerald-950/40" : "text-rose-400 bg-rose-950/40"
                      }`}
                    >
                      {(intv - base).toFixed(3)}
                    </span>
                  </div>
                );
              })}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
