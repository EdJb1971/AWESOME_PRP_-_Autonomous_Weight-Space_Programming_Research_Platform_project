import React, { useState } from "react";
import { apiClient, BenchmarkEvaluationResult } from "../../api/client";
import { ShieldCheck, Play, Zap, AlertTriangle, CheckCircle2, XCircle } from "lucide-react";

interface EvaluationMatrixProps {
  modelId: string;
  activePatchId: string | null;
  onBenchmarkComplete?: (result: BenchmarkEvaluationResult) => void;
}

export const EvaluationMatrix: React.FC<EvaluationMatrixProps> = ({
  modelId,
  activePatchId,
  onBenchmarkComplete,
}) => {
  const [benchmarkSuite, setBenchmarkSuite] = useState("causal-robustness-eval");
  const [split, setSplit] = useState<"val" | "test">("val");
  const [evalResult, setEvalResult] = useState<BenchmarkEvaluationResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleRunEvaluation = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await apiClient.runBenchmark({
        model_id: modelId || "model-active",
        patch_id: activePatchId || "patch-default",
        benchmark_suite: benchmarkSuite,
        split,
      });
      setEvalResult(res);
      if (onBenchmarkComplete) onBenchmarkComplete(res);
    } catch (err: any) {
      setError(err.message || "Benchmark evaluation failed");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="bg-slate-900 border border-slate-800 rounded-xl p-4 flex flex-col h-full overflow-y-auto custom-scrollbar">
      <div className="flex items-center justify-between pb-3 border-b border-slate-800 mb-3">
        <div className="flex items-center gap-2">
          <ShieldCheck className="w-5 h-5 text-indigo-400" />
          <h3 className="font-semibold text-slate-100 text-sm tracking-wide">
            Anti-Contamination Scientific Benchmark Gate
          </h3>
        </div>
        <div className="flex items-center gap-2">
          <span className="text-xs font-mono text-slate-400 bg-slate-950 px-2 py-0.5 rounded border border-slate-800">
            Patch: {activePatchId || "Unpatched Base"}
          </span>
        </div>
      </div>

      <div className="flex flex-wrap items-center gap-3 p-3 bg-slate-950 rounded-lg border border-slate-800 mb-4">
        <div className="flex-1 min-w-[200px]">
          <label className="text-[10px] text-slate-400 block mb-1 uppercase tracking-wider">Suite</label>
          <input
            type="text"
            value={benchmarkSuite}
            onChange={(e) => setBenchmarkSuite(e.target.value)}
            className="w-full bg-slate-900 border border-slate-800 rounded px-2.5 py-1 text-xs text-slate-200 font-mono"
          />
        </div>
        <div>
          <label className="text-[10px] text-slate-400 block mb-1 uppercase tracking-wider">Split</label>
          <div className="flex rounded bg-slate-900 p-0.5 border border-slate-800">
            {(<React.Fragment key="split-selector">
              {(Array.isArray(["val", "test"]) ? (["val", "test"] as const) : []).map((s) => (
                <button
                  key={s}
                  onClick={() => setSplit(s)}
                  className={`px-3 py-1 text-xs rounded uppercase font-mono font-medium transition-colors ${
                    split === s ? "bg-indigo-600 text-white" : "text-slate-400 hover:text-slate-200"
                  }`}
                >
                  {s}
                </button>
              ))}
            </React.Fragment>)}
          </div>
        </div>
        <button
          onClick={handleRunEvaluation}
          disabled={loading}
          className="self-end px-4 py-1.5 bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 text-white rounded-lg text-xs font-medium flex items-center gap-1.5 transition-colors"
        >
          {loading ? <Zap className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
          Evaluate Controls
        </button>
      </div>

      {error && (
        <div className="p-3 bg-rose-950/40 border border-rose-800 rounded-lg text-rose-300 text-xs mb-4">
          {error}
        </div>
      )}

      {evalResult && (
        <div className="space-y-4">
          <div className="p-3 bg-slate-950 rounded-lg border border-slate-800 flex items-center justify-between">
            <div className="flex items-center gap-2">
              {evalResult.regression_detected ? (
                <XCircle className="w-5 h-5 text-rose-400" />
              ) : (
                <CheckCircle2 className="w-5 h-5 text-emerald-400" />
              )}
              <div>
                <span className="text-xs font-semibold text-slate-200 block">
                  Regression Gate Status:
                </span>
                <span
                  className={`text-xs font-mono font-bold ${
                    evalResult.regression_detected ? "text-rose-400" : "text-emerald-400"
                  }`}
                >
                  {evalResult.regression_detected
                    ? "REGRESSION DETECTED (Patch Failed Controls)"
                    : "CLEARED ALL COMPARATIVE CONTROLS"}
                </span>
              </div>
            </div>
            <div className="text-right text-[11px] font-mono text-slate-400">
              Exposure Count: <span className="text-slate-200">{evalResult.exposure_count}</span>
            </div>
          </div>

          <div className="grid grid-cols-2 md:grid-cols-5 gap-2.5">
            <div className="bg-slate-950 p-2.5 rounded-lg border border-slate-800">
              <span className="text-[10px] text-slate-500 uppercase tracking-wider block">Candidate</span>
              <span className="text-base font-mono font-bold text-indigo-300">
                {evalResult.candidate_score.toFixed(4)}
              </span>
            </div>
            <div className="bg-slate-950 p-2.5 rounded-lg border border-slate-800">
              <span className="text-[10px] text-slate-500 uppercase tracking-wider block">Baseline</span>
              <span className="text-base font-mono font-bold text-slate-300">
                {evalResult.controls.unmodified_baseline.toFixed(4)}
              </span>
            </div>
            <div className="bg-slate-950 p-2.5 rounded-lg border border-slate-800">
              <span className="text-[10px] text-slate-500 uppercase tracking-wider block">Random Noise</span>
              <span className="text-base font-mono font-bold text-slate-400">
                {evalResult.controls.random_perturbation.toFixed(4)}
              </span>
            </div>
            <div className="bg-slate-950 p-2.5 rounded-lg border border-slate-800">
              <span className="text-[10px] text-slate-500 uppercase tracking-wider block">Matched Noise</span>
              <span className="text-base font-mono font-bold text-slate-400">
                {evalResult.controls.magnitude_matched_noise.toFixed(4)}
              </span>
            </div>
            <div className="bg-slate-950 p-2.5 rounded-lg border border-slate-800">
              <span className="text-[10px] text-slate-500 uppercase tracking-wider block">Delta Score</span>
              <span
                className={`text-base font-mono font-bold ${
                  evalResult.delta_vs_baseline >= 0 ? "text-emerald-400" : "text-rose-400"
                }`}
              >
                {(evalResult.delta_vs_baseline >= 0 ? "+" : "") + evalResult.delta_vs_baseline.toFixed(4)}
              </span>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
